#!/usr/bin/env python3
"""基于不同特征评估人工和合成语料的可区分性。

用简单、可解释的线性分类器（逻辑回归）在不同“特征视图”下区分人类与合成语料：
  raw        原文字符 1–3 gram TF-IDF（全部信息）
  content    去标点/空白/Emoji/符号后的字符 1–3 gram（只剩“说了什么”）
  stylometry 仅可解释文体特征（compare_sets.py 中的连续+二值特征，但剔除攻击对象/主题类特征）
  length     仅长度（平凡基线）

两个关键的严谨性控制：
  1) 分组交叉验证：先把两个集合合并做 2-gram Jaccard 近重复单链接聚类，同簇样本只会落在同一折，
     防止模板化近重复样本跨折泄漏而高估 AUC；
  2) 话题控制：--topic-control 时剔除命中“群体指向”话题词的样本，检验差异是否只是提示词选题造成。

输出 Markdown（默认 reports/detectability.md）。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import load_sets, near_dup_clusters, strip_surface
from compare_sets import FEATURES_BIN, bin_features, cont_features

TOPIC_RE = re.compile(FEATURES_BIN["target_group"] + r"|小仙女|仙女|母狗")
STYLE_EXCLUDE_PREFIX = ("target_", "theme_", "dehumanize", "pop_culture")


def stylometry_matrix(texts: list[str]) -> np.ndarray:
    rows = []
    for t in texts:
        d = dict(cont_features(t))
        d.update({k: v for k, v in bin_features(t).items() if not k.startswith(STYLE_EXCLUDE_PREFIX)})
        rows.append([d[k] for k in sorted(d)])
    return np.asarray(rows, dtype=float)


def make_model(view: str):
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    if view in ("raw", "content"):
        return make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True), lr)
    return make_pipeline(StandardScaler(), lr)


def featurize(view: str, texts: list[str]):
    if view == "raw":
        return np.asarray(texts, dtype=object)
    if view == "content":
        return np.asarray([strip_surface(t) for t in texts], dtype=object)
    if view == "stylometry":
        return stylometry_matrix(texts)
    if view == "length":
        return np.asarray([[len(t)] for t in texts], dtype=float)
    raise ValueError(view)


def cv_auc(view: str, texts: list[str], y: np.ndarray, groups: list[int], seeds: list[int]) -> list[float]:
    X = featurize(view, texts)
    aucs = []
    for s in seeds:
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        for tr, te in skf.split(np.zeros(len(y)), y, groups):
            m = make_model(view)
            m.fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return aucs


def top_style_coefs(texts: list[str], y: np.ndarray, k: int = 8) -> list[tuple[str, float]]:
    d0 = dict(cont_features(texts[0]))
    d0.update({kk: v for kk, v in bin_features(texts[0]).items() if not kk.startswith(STYLE_EXCLUDE_PREFIX)})
    names = sorted(d0)
    m = make_model("stylometry").fit(stylometry_matrix(texts), y)
    coef = m[-1].coef_[0]
    order = np.argsort(-np.abs(coef))[:k]
    return [(names[i], float(coef[i])) for i in order]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="恰好两个：human=... 与 synth=...（第二个为正类）")
    ap.add_argument("--out", type=Path, default=Path("reports/detectability.md"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--cluster-thr", type=float, default=0.5)
    args = ap.parse_args()

    sets = load_sets(args.set)
    if len(sets) != 2:
        raise SystemExit("需要恰好两个 --set")
    (neg_name, neg), (pos_name, pos) = list(sets.items())

    settings = {"all": (neg, pos)}
    settings["topic_controlled"] = (
        [t for t in neg if not TOPIC_RE.search(t)],
        [t for t in pos if not TOPIC_RE.search(t)],
    )

    md = [f"# A2 可检测性：`{pos_name}`（正类） vs `{neg_name}`", ""]
    md.append(f"5 折 StratifiedGroupKFold × {len(args.seeds)} 个随机种子；分组 = 合并后 2-gram Jaccard ≥ {args.cluster_thr} 的近重复簇。")
    md.append("")
    md += ["| 设置 | n(人类/合成) | 近重复簇数 | raw | content（去表层） | stylometry（不含话题） | length |", "| --- | --- | ---: | --- | --- | --- | --- |"]
    out = {}
    coefs = {}
    for sname, (a, b) in settings.items():
        texts = a + b
        y = np.array([0] * len(a) + [1] * len(b))
        groups = near_dup_clusters(texts, args.cluster_thr)
        res = {v: cv_auc(v, texts, y, groups, args.seeds) for v in ["raw", "content", "stylometry", "length"]}
        out[sname] = {v: [float(np.mean(x)), float(np.std(x))] for v, x in res.items()}
        cells = [f"{np.mean(x):.3f} ± {np.std(x):.3f}" for x in res.values()]
        md.append(f"| {sname} | {len(a)}/{len(b)} | {len(set(groups))} | " + " | ".join(cells) + " |")
        coefs[sname] = top_style_coefs(texts, y)
    md += ["", "## 文体视图中权重最大的特征（标准化后的逻辑回归系数，正值偏向合成）", ""]
    for sname, cs in coefs.items():
        md.append(f"- **{sname}**：" + "，".join(f"`{n}` {c:+.2f}" for n, c in cs))
    md.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md) + "\n", encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps({"auc": out, "style_coefs": coefs}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
