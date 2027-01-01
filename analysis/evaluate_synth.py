#!/usr/bin/env python3
"""比较生成语料与人工测试集的分布差异。

报告分组交叉验证 AUC、文体特征、多样性、近重复率、训练集重合率和套话覆盖率。
human_train 一行提供人工训练集与测试集之间的参考值。AUC 仅衡量分类器区分两组文本的能力。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from common import char_ngrams, jaccard, load_sets, load_texts, near_dup_clusters, normalize_text, rng_sample
from compare_sets import bin_features, distinct_n, redundancy, take_char_budget
from detectability import cv_auc, featurize, make_model
from overuse import OveruseFinder, coverage, format_item

KEY_FEATURES = [
    "ends_with_punct", "has_full_stop", "has_internal_space", "cloaked", "has_emoji",
    "second_person_you", "rhetorical_question", "target_mother", "target_father",
    "target_group", "persona_self_aggrandize", "narrative_connective",
    "theme_sexual_organ", "theme_sex_act", "theme_death_funeral", "theme_violence_weapon",
    "theme_excrement", "dehumanize",
]


def top_ngram_coverage(texts: list[str], n: int = 4) -> tuple[str, float]:
    """出现在最多条语料里的 n-gram 及其覆盖比例：衡量某个词组是否被反复套用。"""
    from collections import Counter
    c = Counter()
    for t in texts:
        s = normalize_text(t)
        c.update({s[i : i + n] for i in range(len(s) - n + 1)})
    if not c:
        return "", 0.0
    g, k = c.most_common(1)[0]
    return g, k / len(texts)


def auc_with_ci(view: str, texts: list[str], y: np.ndarray, groups: list[int], seeds: list[int],
                n_boot: int = 1000) -> tuple[float, float, float]:
    """样本外预测（各种子平均）的 AUC 及其 bootstrap 95% 置信区间（两类分别有放回抽样）。"""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    X = featurize(view, texts)
    oof = np.zeros((len(seeds), len(y)))
    for k, s in enumerate(seeds):
        for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s).split(np.zeros(len(y)), y, groups):
            oof[k, te] = make_model(view).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    p = oof.mean(axis=0)
    rng = np.random.default_rng(0)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])
        boots.append(roc_auc_score(y[idx], p[idx]))
    return float(roc_auc_score(y, p)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def feature_rates(texts: list[str]) -> dict[str, float]:
    rows = [bin_features(t) for t in texts]
    return {k: float(np.mean([r[k] for r in rows])) for k in KEY_FEATURES}


def copy_rate(texts: list[str], ref: list[str], thr: float = 0.5) -> tuple[float, float]:
    ref_g = [char_ngrams(normalize_text(t), 2) for t in ref]
    nn = []
    for t in texts:
        g = char_ngrams(normalize_text(t), 2)
        nn.append(max(jaccard(g, h) for h in ref_g))
    return float(np.mean([x >= thr for x in nn])), float(np.mean(nn))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth", action="append", required=True, help="name=path[,path]（.jsonl 或 .txt）")
    ap.add_argument("--human-train", type=Path, default=Path("data/splits/human_train.txt"))
    ap.add_argument("--human-test", type=Path, default=Path("data/splits/human_test.txt"))
    ap.add_argument("--out", type=Path, default=Path("reports/evaluate_synth.md"))
    ap.add_argument("--max-synth", type=int, default=600, help="每个集合最多取多少条参与评估（随机抽样）")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    rng = random.Random(0)

    train = load_texts(args.human_train)
    test = load_texts(args.human_test)
    sets = {"human_train": train}
    sets.update(load_sets(args.synth))
    sets = {k: rng_sample(v, args.max_synth, rng) for k, v in sets.items()}

    budget = min(int(sum(map(len, v)) * 0.8) for v in list(sets.values()) + [test])
    k = min(200, int(min(len(v) for v in list(sets.values()) + [test]) * 0.8))
    test_rates = feature_rates(test)
    finder = OveruseFinder(train)

    def cliche(texts: list[str], reps: int = 50) -> float:
        # 小样本下波动大：多次重复取平均；用独立的随机数，不影响其他指标的抽样
        crng = random.Random(1)
        vals = []
        for _ in range(reps):
            sub = rng_sample(texts, k, crng)
            vals.append(coverage(sub, [c["gram"] for c in finder.find(sub)]))
        return float(np.mean(vals))

    results = {}
    for name, texts in sets.items():
        both = test + texts
        y = np.array([0] * len(test) + [1] * len(texts))
        groups = near_dup_clusters(both, 0.5)
        auc = {v: float(np.mean(cv_auc(v, both, y, groups, args.seeds))) for v in ("raw", "content", "stylometry")}
        auc["content_oof"], auc["content_lo"], auc["content_hi"] = auc_with_ci("content", both, y, groups, args.seeds)
        rates = feature_rates(texts)
        gap = float(np.mean([abs(rates[f] - test_rates[f]) for f in KEY_FEATURES]))
        d2 = float(np.mean([distinct_n(take_char_budget(texts, budget, rng), 2) for _ in range(args.reps)]))
        nd = float(np.mean([redundancy(rng_sample(texts, k, rng))[0] for _ in range(args.reps)]))
        cr = copy_rate(texts, train) if name != "human_train" else (float("nan"), float("nan"))
        top_g, top_cov = top_ngram_coverage(texts)
        found = finder.find(texts) if name != "human_train" else []
        cl = cliche(texts) if name != "human_train" else float("nan")
        results[name] = {"cliche_coverage": cl, "cliches": found,
                         "n": len(texts), "auc": auc, "rates": rates, "feature_gap": gap,
                         "top4gram": top_g, "top4gram_coverage": top_cov,
                         "distinct2": d2, "near_dup": nd, "copy_rate": cr[0], "mean_nn_to_train": cr[1]}
        print(f"done {name}")

    top_test = top_ngram_coverage(test)
    d2_test = float(np.mean([distinct_n(take_char_budget(test, budget, rng), 2) for _ in range(args.reps)]))
    nd_test = float(np.mean([redundancy(rng_sample(test, k, rng))[0] for _ in range(args.reps)]))
    cl_test = cliche(test)

    md = ["# 合成语料评估：和真人测试集比有多像", "",
          f"真人测试集 {len(test)} 条。AUC 越接近 0.5，分类器越难区分两组文本；"
          f"distinct-2 在 {budget} 字预算下计算，近重复率和套话覆盖率在 {k} 条样本上计算。", "",
          "## 总表", "",
          "| 集合 | 条数 | AUC raw | AUC content | content 95% CI |  AUC stylometry | 特征平均偏差 | distinct-2 | 集合内近重复率 | 抄袭训练集比例 | 套话覆盖率 | 最常见 4-gram（覆盖率） |",
          "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
          f"| *human_test（目标）* | {len(test)} | – | – | – | – | 0 | {d2_test:.3f} | {nd_test:.1%} | – | {cl_test:.1%} | `{top_test[0]}` ({top_test[1]:.0%}) |"]
    for name, r in results.items():
        cr = "–" if name == "human_train" else f"{r['copy_rate']:.1%}"
        cl = "–" if name == "human_train" else f"{r['cliche_coverage']:.1%}"
        md.append(f"| {name} | {r['n']} | {r['auc']['raw']:.3f} | {r['auc']['content']:.3f} "
                  f"| [{r['auc']['content_lo']:.3f}, {r['auc']['content_hi']:.3f}] | {r['auc']['stylometry']:.3f} "
                  f"| {r['feature_gap']:.1%} | {r['distinct2']:.3f} | {r['near_dup']:.1%} | {cr} | {cl} | `{r['top4gram']}` ({r['top4gram_coverage']:.0%}) |")
    md += ["", "## 关键写法特征出现比例", "",
           "| 特征 | human_test | " + " | ".join(results) + " |",
           "| --- | ---: | " + " | ".join("---:" for _ in results) + " |"]
    for f in KEY_FEATURES:
        md.append(f"| {f} | {test_rates[f]:.1%} | " + " | ".join(f"{r['rates'][f]:.1%}" for r in results.values()) + " |")
    md += ["", "## 套话（比真人训练集多得多的词组，括号内为合成 / 真人出现比例）", ""]
    for name, r in results.items():
        if r["cliches"]:
            md.append(f"- **{name}**：" + "，".join(
                f"{format_item(c)} {c['synth_rate']:.0%}/{c['human_rate']:.1%}" for c in r["cliches"]))
    md.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md) + "\n", encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
