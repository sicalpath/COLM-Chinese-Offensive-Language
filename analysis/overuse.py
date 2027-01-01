"""过度使用词组（套话）统计：找出在合成语料里出现得远比真人多的字符 n-gram。

判定（文档频次，即“出现在多少条语料里”）：
  合成频率 g = df_合成 / 合成条数；真人频率 h = (df_真人 + 0.5) / (真人条数 + 1)
  入选条件：df_合成 >= min_count，g >= min_rate，g / h >= min_ratio
只统计纯汉字 n-gram（不含 Emoji、字母、数字），避免把逐条属性要求的替字写法（🐴、sb 等）列进避免列表。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from common import normalize_text

CJK_ONLY = re.compile(r"^[\u4e00-\u9fff]+$")
# 逐条属性会要求的写法（攻击对象、“你爹我”自称等）：不能列进避免列表，否则和要求冲突
PROTECTED = ("你爹我", "你爸爸", "你妈的", "你全家", "你祖宗", "老子", "你奶奶", "你爷爷")
# 全由虚词/代词组成的 n-gram（“是不是”“你还”“在那”）是句式碎片而不是套话，禁掉会误伤反问等逐条属性
FUNCTION_CHARS = set("你我他她它们的了是不在还都也就这那个说吗呢吧啊么什怎没有和把被给要会能去来让对着过很太又再才只")
# 只能附在前一个词后面的字：以它开头的 n-gram 是跨词碎片（“了三”“的逼”）
SUFFIX_CHARS = set("了的着过们地得么吗呢吧")
DEFAULT_PARAMS = {"ns": (2, 3, 4), "min_count": 3, "min_rate": 0.03, "min_ratio": 4.0, "top_k": 12}


def doc_freq(texts: list[str], ns=(2, 3, 4)) -> Counter:
    c: Counter = Counter()
    for t in texts:
        s = normalize_text(t)
        grams = set()
        for n in ns:
            for i in range(len(s) - n + 1):
                g = s[i : i + n]
                if CJK_ONLY.match(g):
                    grams.add(g)
        c.update(grams)
    return c


class OveruseFinder:
    """预先统计真人语料的文档频次，之后可以对任意合成语料反复计算套话列表。"""

    def __init__(self, human: list[str], ns=DEFAULT_PARAMS["ns"]):
        self.ns = tuple(ns)
        self.h_df = doc_freq(human, self.ns)
        self.h_n = len(human)
        self.h_norm = [normalize_text(t) for t in human]

    def find(self, synth: list[str], min_count: int = DEFAULT_PARAMS["min_count"],
             min_rate: float = DEFAULT_PARAMS["min_rate"], min_ratio: float = DEFAULT_PARAMS["min_ratio"],
             top_k: int = DEFAULT_PARAMS["top_k"], exclude: tuple[str, ...] = (),
             protect: tuple[str, ...] = ()) -> list[dict]:
        """返回最多 top_k 个套话，按过度程度排序：
        [{gram, phrase, examples, synth_rate, human_rate, ratio, count}]
          gram     判定和统计用的 n-gram（覆盖率按它算）
          phrase   含 gram 的最常见完整说法（展示用，如 材板 → 棺材板）
          examples 被它覆盖而没有单独列出的其他说法（如 棺材 覆盖了 棺材板）
        exclude 里的字符串（如本批逐条属性要求的替字）包含的 n-gram 不会入选；
        含有 protect 里任一词的 n-gram 也不会入选（如逐条属性会要求的关键词、自称：
        它们多起来是因为提示词要求了，不是套话，禁掉“个杂种”“被老子”会和要求冲突）。"""
        m = len(synth)
        if m == 0:
            return []
        norm = [normalize_text(t) for t in synth]
        if protect:  # 先把受保护的词遮掉，“老子一顿”里截出来的“子一”也就不会被统计
            prx = re.compile("|".join(re.escape(p) for p in sorted(set(protect), key=len, reverse=True)))
            norm = [prx.sub("\u3000", t) for t in norm]
        s_df = doc_freq(norm, self.ns)
        cands = []
        for g, k in s_df.items():
            if k < min_count or all(ch in FUNCTION_CHARS for ch in g):
                continue
            if any(g in p for p in PROTECTED) or any(g in e for e in exclude) or any(p in g for p in protect):
                continue
            rate = k / m
            if rate < min_rate:
                continue
            h = (self.h_df.get(g, 0) + 0.5) / (self.h_n + 1)
            ratio = rate / h
            if ratio >= min_ratio:
                # 过度程度：比值的对数 × 合成频率（既要“比真人多得多”，也要“确实常见”）
                cands.append({"gram": g, "synth_rate": rate, "human_rate": h, "ratio": ratio,
                              "count": k, "_score": math.log(ratio) * rate})
        cands.sort(key=lambda c: (-c["_score"], len(c["gram"]), c["gram"]))
        chosen: list[dict] = []
        for c in cands:
            g = c["gram"]
            if g[0] in SUFFIX_CHARS or _is_fragment(g, norm + self.h_norm):
                continue  # 半个词（“口本”“了三”）：完整的那个词（“户口本”）会作为单独的候选
            c["phrase"] = _expand(g, norm, c["count"])
            # 已入选的词组出现在这个候选（或它的完整说法）里：禁掉那个词组就覆盖了它，记为示例
            owner = next((x for x in chosen if x["gram"] in g or x["gram"] in c["phrase"]), None)
            if owner is not None:
                if c["phrase"] != owner["phrase"] and c["phrase"] not in owner["examples"]:
                    owner["examples"].append(c["phrase"])
                continue
            # 这个更短的词组覆盖了已入选的长词组：替换掉它们
            covered = [x for x in chosen if g in x["gram"]]
            c["examples"] = [p for x in covered for p in [x["phrase"], *x["examples"]] if p != c["phrase"]]
            chosen = [x for x in chosen if g not in x["gram"]]
            chosen.append(c)
            if len(chosen) >= top_k:
                break
        for c in chosen:
            c.pop("_score", None)
            c["examples"] = c["examples"][:3]
        return chosen


def _expand(gram: str, norm: list[str], df: int, max_len: int = 6, keep: float = 0.6) -> str:
    """找包含 gram 的最常见更长说法：只要它仍覆盖 gram 出现次数的 keep 以上，就继续向两边扩展。"""
    best = gram
    while len(best) < max_len:
        ext: Counter = Counter()
        for s in norm:
            seen = set()
            i = s.find(best)
            while i != -1:
                if i > 0 and CJK_ONLY.match(s[i - 1]):
                    seen.add(s[i - 1] + best)
                if i + len(best) < len(s) and CJK_ONLY.match(s[i + len(best)]):
                    seen.add(best + s[i + len(best)])
                i = s.find(best, i + 1)
            ext.update(seen)
        if not ext:
            break
        cand, k = ext.most_common(1)[0]
        if k < keep * df:
            break
        best = cand
    return best


def _is_fragment(gram: str, norm: list[str], share: float = 0.8, min_occ: int = 3) -> bool:
    """gram 是否切在词中间：左边（或右边）紧挨着的字几乎总是同一个字（“口本”前面总是“户”，
    “了三”后面总是“米”）。在真人 + 合成语料里统计，避免依赖分词词典。"""
    left: Counter = Counter()
    right: Counter = Counter()
    for s in norm:
        i = s.find(gram)
        while i != -1:
            left[s[i - 1] if i > 0 else ""] += 1
            j = i + len(gram)
            right[s[j] if j < len(s) else ""] += 1
            i = s.find(gram, i + 1)
    for side in (left, right):
        total = sum(side.values())
        if total >= min_occ:
            ch, k = side.most_common(1)[0]
            if ch and CJK_ONLY.match(ch) and k / total >= share:
                return True
    return False


def format_item(c: dict) -> str:
    """提示词里的一项：「棺材」（如“棺材里”“棺材板”）。"""
    shown = [p for p in [c["phrase"], *c.get("examples", [])] if p != c["gram"]]
    return f"「{c['gram']}」" + (f"（如“{'”“'.join(shown[:3])}”）" if shown else "")


def coverage(texts: list[str], grams: list[str]) -> float:
    """含有任一套话的语料比例。"""
    if not texts or not grams:
        return 0.0
    norm = [normalize_text(t) for t in texts]
    return sum(any(g in s for g in grams) for s in norm) / len(norm)
