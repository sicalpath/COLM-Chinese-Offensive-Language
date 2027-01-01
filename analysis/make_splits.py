#!/usr/bin/env python3
"""按字符二元组 Jaccard 近重复簇划分训练集与测试集。

只有训练集可用于构造对话。测试集留作生成质量评估。
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from common import load_texts, near_dup_clusters


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("data/provenance/human.txt"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--cluster-thr", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--prefix", default="human", help="输出文件名前缀：<prefix>_train.txt / <prefix>_test.txt")
    args = ap.parse_args()

    texts = load_texts(args.input)
    clusters = defaultdict(list)
    for t, c in zip(texts, near_dup_clusters(texts, args.cluster_thr)):
        clusters[c].append(t)
    groups = list(clusters.values())
    random.Random(args.seed).shuffle(groups)

    target = int(round(len(texts) * args.test_ratio))
    test, train = [], []
    for g in groups:
        (test if len(test) + len(g) <= target else train).extend(g)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.prefix}_train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (args.out_dir / f"{args.prefix}_test.txt").write_text("\n".join(test) + "\n", encoding="utf-8")
    print(f"clusters={len(groups)} train={len(train)} test={len(test)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
