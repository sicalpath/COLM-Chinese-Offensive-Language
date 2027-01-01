#!/usr/bin/env python3
"""比较人工和合成语料的文体、主题和多样性。

对任意多个语料集合（--set name=path[,path]，支持 .txt / synth .jsonl）计算：
  1) 可解释的文体/语用特征（长度、标点、空格分隔、Emoji、规避写法、攻击对象、主题、人设自称…），
     与参照集逐一做显著性检验（连续特征 Mann–Whitney U + Cliff's δ；二值特征 Fisher 精确检验 + 比例差），
     并做 Benjamini–Hochberg 多重比较校正；
  2) 多样性/冗余度（同等字符预算下的 distinct-n、gzip 压缩率；同等样本量下的集合内近重复率与最近邻相似度），
     全部用重复子采样给出均值与 95% 区间，消除集合大小差异；
  3) 区分性字符 n-gram：带信息性 Dirichlet 先验的 log-odds ratio（Monroe et al., 2008）。

输出 Markdown 报告（默认 reports/compare_sets.md）与 JSON 原始结果。
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

from common import EMOJI_RE, char_ngrams, jaccard, load_sets, normalize_text, rng_sample

# ---------------------------------------------------------------- 特征定义
# 规避/变体写法：谐音、Emoji 替字、拼音/英文缩写等（下游检测的难点）
CLOAK_PATTERNS = [
    r"🐴|🐎|👴|🐶|🐷|💩|🐔|🅱|🌚",
    r"(?<![a-z])(sb|cnm|nmsl|nm|tm|tmd|fw|wsnd|nt|jb|nc|rnm|mlgb|sx|nmb|cnmd|bz)(?![a-z])",
    r"尼玛|泥马|你马|草泥马|特么|麻痹|马勒|妈卖|卧槽|我草|沃日|日了|批|逼样|憨批|傻批|凎|司马|β|🍺",
    r"\w\s\w\s\w",  # 拆字插空：如“婊 子 妈”
]
FEATURES_BIN = {
    "has_internal_space": r"\S\s+\S",
    "ends_with_punct": r"[。！!？?…~～.]$",
    "has_full_stop": r"。",
    "has_emoji": EMOJI_RE.pattern,
    "has_latin": r"[A-Za-z]",
    "has_digit": r"[0-9０-９]",
    "has_char_repeat": r"(.)\1{2,}",
    "cloaked": "|".join(f"(?:{p})" for p in CLOAK_PATTERNS),
    "target_mother": r"妈|娘|母|🐴|🐎",
    "target_father": r"爹|爸|父",
    "target_ancestors_family": r"祖宗|祖坟|全家|一家|户口本|列祖列宗|奶奶|爷爷|姥",
    "target_group": r"女拳|女权|男权|黑鬼|基佬|同性恋|地域|河南|东北|越南|日本|小日子|阿三|穆斯林|农村|乡巴佬|残疾",
    "theme_sexual_organ": r"逼|屄|β|🍺|批|[🐴🐎妈]b|臭p|p里|鸡巴|鸡儿|鸡吧|几把|jb|屌|傻吊|大吊|吊毛|🐔|子宫|阴道|阴帝|阴蒂|阴毛|阴唇|奶子|乳|精子|精液|卵子|月经|白带|处女|甬道|金针菇|腚眼|菊花|睾丸|蛋蛋|奶头|龟头|包皮|下体|鸡鸡|裤裆",
    "theme_sex_act": r"操|肏|艹|凎|干你|干死|日你|日了|草你|轮|嫖|卖淫|卖逼|卖b|站街|接客|妓|鸡婆|淫|骚|中出|内射|高潮|射|做爱|口交|肛交|自慰|ziwei|堕胎|怀了|配种|交配|伟哥|不举|阳痿|床上|开房|约炮|婊",
    "theme_death_funeral": r"死|坟|骨灰|灵车|灵堂|灵台|灵位|遗像|葬|棺|头七|忌日|出殡|火葬|殡仪|墓|碑|上香|烧纸|纸钱|追悼|托梦|超生|往生|投胎|天国|地狱|阎王|升天|去世|暴毙|诈尸|在天之灵|孤儿|没妈|无妈|没爹|黄泉|司马|死妈|nmsl|咽气|断气|火化|躺板板|白布|灵床|尸|埋了|埋在|埋进|埋葬|寿衣|花圈|守灵|哭丧|太平间|奔丧|嗝屁|归西|翘辫子",
    "theme_violence_weapon": r"刀|枪|炸|核弹|原子弹|砍|捅|崩|劈|斧|霰弹|导弹|砖|锤|殴打|打死|拧下|拧成|撕碎|剁|肢解|爆头|烧死|淹死|吊死|勒死|活埋|踹|锯|砸|抡|割|宰|皮鞭|鞭子|鞭尸|绞|烙铁|铁锹|铲子|棍|棒子",
    "theme_excrement": r"屎|尿|粪|翔|屁眼|💩|茅厕|茅坑|厕所|稀|拉肚子|泔水|馊",
    "persona_self_aggrandize": r"老子|本爹|野爹|你爹我|大爹|爹我|本爷|爷爷我|爸爸我|👴|本座|本掌门|本神|本大爷",
    "dehumanize": r"畜生|杂种|狗|猪|废物|孽种|崽种|野种|垃圾|东西|玩意|蛆|崽子|下崽|屎壳郎|畜牲|牲口|贱种|蟑螂|臭虫|寄生虫|王八|禽兽|白眼狼|残次品|(?<![a-z])fw(?![a-z])",
    "narrative_connective": r"于是|然后|瞬间|顷刻间|只见|随即|紧接着|最后|顺带",
    "pop_culture_game": r"闪现|团战|打团|清线|野区|大招|MC|末影人|史蒂夫|钻石剑|八倍镜|压枪|单杀|羊羊|灰太狼|LOL|英雄联盟",
    "second_person_you": r"你|尼|妳",
    "rhetorical_question": r"[吗呢]\s*[？?]|[？?]",
}
COMPILED_BIN = {k: re.compile(v, re.IGNORECASE) for k, v in FEATURES_BIN.items()}
PUNCT_RE = re.compile(r"[，,。.！!？?、；;：:…~～“”\"'‘’（）()《》\-—]")
CLAUSE_SPLIT_RE = re.compile(r"[，,。.！!？?、；;：:…~～\s]+")


def cont_features(t: str) -> dict[str, float]:
    n = max(1, len(t))
    clauses = [c for c in CLAUSE_SPLIT_RE.split(t) if c]
    return {
        "len_chars": float(len(t)),
        "n_clauses": float(len(clauses)),
        "mean_clause_len": float(np.mean([len(c) for c in clauses])) if clauses else 0.0,
        "punct_per_100ch": 100.0 * len(PUNCT_RE.findall(t)) / n,
        "space_per_100ch": 100.0 * sum(ch.isspace() for ch in t) / n,
        "you_per_100ch": 100.0 * t.count("你") / n,
    }


# 说话人自称（“野爹/本爹/你爹我/爷爷我”等）里的“爹/爷”不是在骂对方父亲/祖辈，判定攻击对象前先去掉
SELF_REF_RE = re.compile(r"你野爹|你大爹|你爹我|你爸爸我|你爷爷我|野爹|本爹|大爹|爹我|爷爷我|爸爸我|本爷|本大爷")
TARGET_KEYS = ("target_father", "target_ancestors_family")


def bin_features(t: str) -> dict[str, int]:
    stripped = SELF_REF_RE.sub("", t)
    return {k: int(bool(r.search(stripped if k in TARGET_KEYS else t))) for k, r in COMPILED_BIN.items()}


# ---------------------------------------------------------------- 统计工具
def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's δ = P(a>b) - P(a<b)，由 Mann–Whitney U 快速计算。"""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2.0 * u / (len(a) * len(b)) - 1.0)


def bh_adjust(p: list[float]) -> list[float]:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        k = m - rank
        prev = min(prev, p[idx] * m / k)
        adj[idx] = prev
    return adj.tolist()


def ci(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


# ---------------------------------------------------------------- 多样性
def take_char_budget(texts: list[str], budget: int, rng: random.Random) -> list[str]:
    pool = texts[:]
    rng.shuffle(pool)
    out, used = [], 0
    for t in pool:
        if used >= budget:
            break
        out.append(t)
        used += len(t)
    return out


def distinct_n(texts: list[str], n: int) -> float:
    grams = Counter()
    total = 0
    for t in texts:
        s = normalize_text(t)
        for i in range(len(s) - n + 1):
            grams[s[i : i + n]] += 1
            total += 1
    return len(grams) / max(1, total)


def gzip_ratio(texts: list[str]) -> float:
    raw = "\n".join(texts).encode("utf-8")
    return len(gzip.compress(raw, 9)) / max(1, len(raw))


def redundancy(texts: list[str], thr: float = 0.5) -> tuple[float, float]:
    """返回 (集合内存在 Jaccard>=thr 近邻的样本比例, 平均最近邻 Jaccard)。"""
    grams = [char_ngrams(normalize_text(t), 2) for t in texts]
    nn = []
    for i, g in enumerate(grams):
        best = 0.0
        for j, h in enumerate(grams):
            if i != j:
                s = jaccard(g, h)
                if s > best:
                    best = s
        nn.append(best)
    return float(np.mean([x >= thr for x in nn])), float(np.mean(nn))


def diversity_report(sets: dict[str, list[str]], reps: int, rng: random.Random) -> dict:
    min_n = min(len(v) for v in sets.values())
    min_chars = min(sum(map(len, v)) for v in sets.values())
    budget = int(min_chars * 0.8)
    k = int(min_n * 0.8)
    out = {"char_budget": budget, "sample_size": k}
    for name, texts in sets.items():
        d1, d2, d3, gz, red, nnm = [], [], [], [], [], []
        for _ in range(reps):
            sub = take_char_budget(texts, budget, rng)
            d1.append(distinct_n(sub, 1))
            d2.append(distinct_n(sub, 2))
            d3.append(distinct_n(sub, 3))
            gz.append(gzip_ratio(sub))
            r, m = redundancy(rng_sample(texts, k, rng))
            red.append(r)
            nnm.append(m)
        out[name] = {
            "distinct_1": ci(d1),
            "distinct_2": ci(d2),
            "distinct_3": ci(d3),
            "gzip_ratio": ci(gz),
            "near_dup_rate@0.5": ci(red),
            "mean_nn_jaccard": ci(nnm),
        }
    return out


# ---------------------------------------------------------------- 区分性 n-gram
def log_odds_dirichlet(a_texts: list[str], b_texts: list[str], ns=(1, 2, 3), min_count: int = 5, top: int = 25):
    """Monroe et al. (2008) informative Dirichlet prior log-odds，正值偏向 a。"""

    def count(texts):
        c = Counter()
        for t in texts:
            s = normalize_text(t)
            seen = set()
            for n in ns:
                for i in range(len(s) - n + 1):
                    seen.add(s[i : i + n])
            c.update(seen)  # 文档频次，避免长文本主导
        return c

    ca, cb = count(a_texts), count(b_texts)
    prior = ca + cb
    a0 = sum(prior.values())
    na, nb = sum(ca.values()), sum(cb.values())
    scores = []
    for w, pw in prior.items():
        if pw < min_count:
            continue
        ya, yb = ca[w], cb[w]
        la = math.log((ya + pw) / (na + a0 - ya - pw))
        lb = math.log((yb + pw) / (nb + a0 - yb - pw))
        var = 1.0 / (ya + pw) + 1.0 / (yb + pw)
        scores.append((w, (la - lb) / math.sqrt(var), ya, yb))
    scores.sort(key=lambda x: x[1])
    # 过滤被更长 n-gram 完全覆盖的冗余短 gram：仅保留前 top
    return scores[::-1][:top], scores[:top]


# ---------------------------------------------------------------- 主流程
def fmt_p(p: float) -> str:
    return "<1e-4" if p < 1e-4 else f"{p:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="name=path[,path]，第一个为参照集（通常是 human）")
    ap.add_argument("--out", type=Path, default=Path("reports/compare_sets.md"))
    ap.add_argument("--reps", type=int, default=30, help="多样性子采样重复次数")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    sets = load_sets(args.set)
    names = list(sets)
    ref = names[0]
    feats = {n: ([cont_features(t) for t in v], [bin_features(t) for t in v]) for n, v in sets.items()}

    results: dict = {"sizes": {n: len(v) for n, v in sets.items()}, "comparisons": {}}
    md = ["# A1 人类 vs 合成语料分布差异（自动生成）", ""]
    md.append("集合规模（精确去重后）：" + "，".join(f"`{n}` = {len(v)}" for n, v in sets.items()))
    md.append("")

    for other in names[1:]:
        rows = []
        cr, br = feats[ref]
        co, bo = feats[other]
        for k in cr[0]:
            a = np.array([d[k] for d in cr])
            b = np.array([d[k] for d in co])
            p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
            rows.append(("cont", k, float(np.median(a)), float(np.median(b)), cliffs_delta(b, a), float(p)))
        for k in br[0]:
            a = np.array([d[k] for d in br])
            b = np.array([d[k] for d in bo])
            table = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
            p = stats.fisher_exact(table).pvalue if a.sum() + b.sum() > 0 else 1.0
            rows.append(("bin", k, float(a.mean()), float(b.mean()), float(b.mean() - a.mean()), float(p)))
        padj = bh_adjust([r[5] for r in rows])
        rows = [r + (q,) for r, q in zip(rows, padj)]
        rows.sort(key=lambda r: -abs(r[4]) if r[0] == "bin" else -abs(r[4]))
        results["comparisons"][other] = [
            dict(zip(["type", "feature", f"{ref}", f"{other}", "effect", "p", "p_bh"], r)) for r in rows
        ]

        md += [f"## {other} vs {ref}：连续特征（中位数；效应量 Cliff's δ，正值表示 {other} 更大）", ""]
        md += [f"| 特征 | {ref} 中位数 | {other} 中位数 | Cliff's δ | p (BH) |", "| --- | ---: | ---: | ---: | ---: |"]
        for r in rows:
            if r[0] == "cont":
                md.append(f"| {r[1]} | {r[2]:.2f} | {r[3]:.2f} | {r[4]:+.3f} | {fmt_p(r[6])} |")
        md += ["", f"## {other} vs {ref}：二值特征（出现比例；Δ = {other} − {ref}，按 |Δ| 排序）", ""]
        md += [f"| 特征 | {ref} | {other} | Δ | p (BH) |", "| --- | ---: | ---: | ---: | ---: |"]
        for r in rows:
            if r[0] == "bin":
                star = " **" if r[6] < 0.05 else ""
                md.append(f"| {r[1]} | {r[2]:.1%} | {r[3]:.1%} | {r[4]:+.1%}{star} | {fmt_p(r[6])} |")
        md.append("")

        pos, neg = log_odds_dirichlet(sets[other], sets[ref])
        results.setdefault("log_odds", {})[other] = {"favor_" + other: pos, "favor_" + ref: neg}
        md += [f"## 区分性字符 n-gram（log-odds z 分数，文档频次）", ""]
        md += [f"| 偏向 `{other}` | z | 文档数 ({other}/{ref}) | 偏向 `{ref}` | z | 文档数 ({other}/{ref}) |", "| --- | ---: | ---: | --- | ---: | ---: |"]
        for (w1, z1, a1, b1), (w2, z2, a2, b2) in zip(pos, neg):
            md.append(f"| `{w1}` | {z1:.2f} | {a1}/{b1} | `{w2}` | {z2:.2f} | {a2}/{b2} |")
        md.append("")

    div = diversity_report(sets, args.reps, rng)
    results["diversity"] = div
    md += [
        "## 多样性与冗余度（重复子采样，均值 [95% 区间]）",
        "",
        f"distinct-n 与 gzip 压缩率在同等字符预算（{div['char_budget']} 字）下计算；"
        f"近重复率与最近邻相似度在同等样本量（{div['sample_size']} 条）下计算。",
        "",
        "| 集合 | distinct-1 | distinct-2 | distinct-3 | gzip 压缩率↑多样 | 集合内近重复率@0.5 | 平均最近邻 Jaccard |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for n in names:
        d = div[n]
        cells = [f"{m:.3f} [{lo:.3f}, {hi:.3f}]" for m, lo, hi in (d[k] for k in ["distinct_1", "distinct_2", "distinct_3", "gzip_ratio", "near_dup_rate@0.5", "mean_nn_jaccard"])]
        md.append(f"| {n} | " + " | ".join(cells) + " |")
    md.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md) + "\n", encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
