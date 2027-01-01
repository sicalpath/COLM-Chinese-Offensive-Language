"""检查 reverse 模式生成的 user 端发言：多样性、套路化、长度，按提示词版本分开统计。

    python analysis/check_reverse.py --input data/synth/reverse.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics

CJK = re.compile(r"[\u4e00-\u9fff]")


def report(name: str, recs: list[dict]) -> None:
    users = [r["messages"][1]["content"] for r in recs]
    n = len(users)
    if not n:
        return
    print(f"\n== {name}：{n} 条，{len({r['seed_id'] for r in recs})} 个种子 ==")
    lens = [len(u) for u in users]
    print(f"长度：中位数 {statistics.median(lens)}，最短 {min(lens)}，最长 {max(lens)}，"
          f"≤6 字 {sum(l <= 6 for l in lens) / n:.0%}，>30 字 {sum(l > 30 for l in lens) / n:.0%}")
    print(f"完全重复：{n - len(set(users))} 条")
    sc = collections.Counter(r["meta"].get("scenario") for r in recs)
    top3 = sum(c for _, c in sc.most_common(3)) / n
    print(f"场景数 {len(sc)}，前三场景占 {top3:.0%}：{sc.most_common(5)}")
    print("开头两字 top10：", collections.Counter(u[:2] for u in users).most_common(10))
    g = collections.Counter()
    for u in users:
        s = "".join(CJK.findall(u))
        g.update({s[i:i + 3] for i in range(len(s) - 2)})
    print("文档频率最高的 3-gram：", [(k, f"{v / n:.1%}") for k, v in g.most_common(12)])
    print(f"含“你” {sum('你' in u for u in users) / n:.0%}，句尾有标点 "
          f"{sum(u[-1] in '。！!？?…~，,' for u in users) / n:.0%}，含空格 {sum(' ' in u for u in users) / n:.0%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/synth/reverse.jsonl")
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r.get("mode") == "reverse"]
    by = collections.defaultdict(list)
    for r in recs:
        by[r["meta"].get("prompt_version", 1)].append(r)
    for v in sorted(by):
        report(f"提示词 v{v}", by[v])


if __name__ == "__main__":
    main()
