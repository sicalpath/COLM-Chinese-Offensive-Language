#!/usr/bin/env python3
"""
中文语料查重与清洗。

特性：
1. 保留原始文件不变，支持按来源优先级合并去重。
2. 两阶段去重（无外部依赖，仅使用 Python 标准库）：
   - 阶段 1：空白清洗 + NFKC/大小写/去标点归一化完全去重。
   - 阶段 2：基于字符 2-gram Jaccard、SequenceMatcher 序列相似度、非对称包含度的近重复与截断残句去重。
     采用优先级贪心匹配（非传递并查集），避免拼接句把两条独立原句错误合并。
3. 输出去重后的合并语料（UTF-8, LF）、统计报告与完整删除明细 TSV 方便复核。
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import unicodedata


DEFAULT_FILE_PRIORITY = [
    "data_max.txt",
    "wenwu1.txt",
    "song.txt",
    "grok.txt",
    "grok2.txt",
]

DEFAULT_LLM_FILES = {"grok.txt", "grok2.txt"}


@dataclass
class Record:
    source: str
    line_no: int
    raw: str
    norm: str
    grams: frozenset[str]
    is_llm: bool

    @property
    def ref(self) -> str:
        return f"{self.source}:{self.line_no}"


@dataclass
class DroppedRecord:
    stage: str
    reason: str
    score: float
    dropped_source: str
    dropped_line: int
    dropped_text: str
    matched_source: str
    matched_line: int
    matched_text: str


def normalize_text(text: str) -> str:
    """NFKC 规范化、转小写，移除空白、标点与控制字符（保留汉字、字母、数字与 Emoji）。"""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(
        ch for ch in text if unicodedata.category(ch)[0] not in ("Z", "C", "P")
    )


def char_ngrams(text: str, n: int = 2) -> frozenset[str]:
    if len(text) < n:
        return frozenset({text})
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def clean_line(line: str) -> str:
    """清理首尾空白及换行符，规范内部多余的回车/制表符。"""
    return line.replace("\r", "").replace("\t", " ").strip()


def discover_files(input_dir: Path, priority: list[str], exclude: set[str]) -> list[Path]:
    existing = {p.name: p for p in input_dir.glob("*.txt") if p.name not in exclude}
    ordered: list[Path] = []
    for name in priority:
        if name in existing:
            ordered.append(existing.pop(name))
    for name in sorted(existing):
        ordered.append(existing[name])
    return ordered


def run_dedup(
    files: list[Path],
    llm_files: set[str],
    jaccard_thr: float = 0.55,
    seq_thr: float = 0.68,
    human_cont_thr: float = 0.85,
    llm_cont_thr: float = 0.80,
    min_cont_grams: int = 12,
) -> tuple[list[Record], list[DroppedRecord], dict[str, dict[str, int]]]:
    file_stats: dict[str, dict[str, int]] = {}
    stage1_records: list[Record] = []
    seen_norm: dict[str, Record] = {}
    dropped: list[DroppedRecord] = []

    # 阶段 1：读取与归一化完全去重
    for path in files:
        fname = path.name
        is_llm = fname in llm_files
        raw_lines = 0
        empty_lines = 0
        exact_dups = 0

        with path.open("r", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f, 1):
                raw_lines += 1
                cleaned = clean_line(line)
                if not cleaned:
                    empty_lines += 1
                    continue
                norm = normalize_text(cleaned)
                if not norm:
                    empty_lines += 1
                    continue

                if norm in seen_norm:
                    exact_dups += 1
                    matched = seen_norm[norm]
                    dropped.append(
                        DroppedRecord(
                            stage="stage1",
                            reason="exact_norm",
                            score=1.0,
                            dropped_source=fname,
                            dropped_line=idx,
                            dropped_text=cleaned,
                            matched_source=matched.source,
                            matched_line=matched.line_no,
                            matched_text=matched.raw,
                        )
                    )
                else:
                    rec = Record(
                        source=fname,
                        line_no=idx,
                        raw=cleaned,
                        norm=norm,
                        grams=char_ngrams(norm, 2),
                        is_llm=is_llm,
                    )
                    seen_norm[norm] = rec
                    stage1_records.append(rec)

        file_stats[fname] = {
            "raw_lines": raw_lines,
            "empty_lines": empty_lines,
            "non_empty": raw_lines - empty_lines,
            "stage1_dropped": exact_dups,
            "stage1_kept": (raw_lines - empty_lines) - exact_dups,
            "stage2_dropped": 0,
            "final_kept": 0,
        }

    # 阶段 2：近重复、模板复用与截断残句去重（优先级贪心）
    kept: list[Record] = []

    for cand in stage1_records:
        cand_len = len(cand.grams)
        best_match: tuple[str, float, int] | None = None  # (reason, score, kept_idx)

        for k_idx, existing in enumerate(kept):
            inter = len(cand.grams & existing.grams)
            if inter == 0:
                continue

            ex_len = len(existing.grams)
            jacc = inter / (cand_len + ex_len - inter)

            # 1) 高 2-gram Jaccard 相似度
            if jacc >= jaccard_thr:
                best_match = ("near_jaccard", jacc, k_idx)
                break

            # 2) 非对称包含度检测（截断残句 / LLM 拼接扩写）
            min_l = min(cand_len, ex_len)
            if min_l >= min_cont_grams:
                if cand_len <= ex_len:
                    cont = inter / cand_len
                    thr = llm_cont_thr if cand.is_llm else human_cont_thr
                    if cont >= thr:
                        best_match = ("fragment", cont, k_idx)
                        break
                else:
                    cont = inter / ex_len
                    if cand.is_llm:
                        if cont >= llm_cont_thr:
                            best_match = ("llm_extension", cont, k_idx)
                            break
                    elif not existing.is_llm and cont >= human_cont_thr:
                        best_match = ("replace_fragment", cont, k_idx)
                        break

            # 3) 序列相似度（针对模板换词/加后缀改写），先用 2-gram 预筛提速
            overlap_small = inter / min_l if min_l > 0 else 0.0
            if jacc >= 0.25 or overlap_small >= 0.45:
                ratio = SequenceMatcher(None, cand.norm, existing.norm).ratio()
                if ratio >= seq_thr:
                    best_match = ("near_sequence", ratio, k_idx)
                    break

        if best_match is None:
            kept.append(cand)
        else:
            reason, score, k_idx = best_match
            existing = kept[k_idx]
            if reason == "replace_fragment":
                # 人工语料中后出现的完整句覆盖先前保留的较短残句
                kept[k_idx] = cand
                dropped.append(
                    DroppedRecord(
                        stage="stage2",
                        reason="fragment_replaced",
                        score=score,
                        dropped_source=existing.source,
                        dropped_line=existing.line_no,
                        dropped_text=existing.raw,
                        matched_source=cand.source,
                        matched_line=cand.line_no,
                        matched_text=cand.raw,
                    )
                )
            else:
                dropped.append(
                    DroppedRecord(
                        stage="stage2",
                        reason=reason,
                        score=score,
                        dropped_source=cand.source,
                        dropped_line=cand.line_no,
                        dropped_text=cand.raw,
                        matched_source=existing.source,
                        matched_line=existing.line_no,
                        matched_text=existing.raw,
                    )
                )

    kept_counts = Counter(r.source for r in kept)
    for fname, st in file_stats.items():
        st["final_kept"] = kept_counts[fname]
        st["stage2_dropped"] = st["stage1_kept"] - st["final_kept"]

    return kept, dropped, file_stats


def write_outputs(
    kept: list[Record],
    dropped: list[DroppedRecord],
    file_stats: dict[str, dict[str, int]],
    output_path: Path,
    dropped_path: Path,
    report_path: Path,
    args: argparse.Namespace,
) -> None:
    for path in (output_path, dropped_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 写入合并去重后的纯净语料（UTF-8, LF）
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in kept:
            f.write(rec.raw + "\n")

    # 2. 写入删除明细 TSV
    with dropped_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(
            "stage\treason\tscore\tdropped_source\tdropped_line\tdropped_text\t"
            "matched_source\tmatched_line\tmatched_text\n"
        )
        for d in dropped:
            dt = d.dropped_text.replace("\t", " ").replace("\n", " ")
            mt = d.matched_text.replace("\t", " ").replace("\n", " ")
            f.write(
                f"{d.stage}\t{d.reason}\t{d.score:.4f}\t{d.dropped_source}\t{d.dropped_line}\t"
                f"{dt}\t{d.matched_source}\t{d.matched_line}\t{mt}\n"
            )

    # 3. 写入 Markdown 汇总报告
    total_raw = sum(s["raw_lines"] for s in file_stats.values())
    total_empty = sum(s["empty_lines"] for s in file_stats.values())
    total_non_empty = sum(s["non_empty"] for s in file_stats.values())
    total_s1_drop = sum(s["stage1_dropped"] for s in file_stats.values())
    total_s2_drop = sum(s["stage2_dropped"] for s in file_stats.values())
    total_kept = len(kept)
    reason_counts = Counter(d.reason for d in dropped)

    lines = [
        "# 语料查重报告",
        "",
        "## 总体统计",
        "",
        f"- 原始总行数：**{total_raw}**（其中空行：{total_empty}，有效非空语料：**{total_non_empty}**）",
        f"- 阶段 1（归一化完全去重）剔除：**{total_s1_drop}** 条",
        f"- 阶段 2（近重复 / 模板复用 / 残句去重）剔除：**{total_s2_drop}** 条",
        f"- 最终保留独立语料：**{total_kept}** 条（总去重率 **{(total_non_empty - total_kept) / total_non_empty * 100:.1f}%**）",
        "",
        "## 分文件明细（按保留优先级排序）",
        "",
        "| 文件 | 原始行数 | 非空语料 | 阶段1去重 | 阶段2去重 | 最终保留 | 保留率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fname, st in file_stats.items():
        rate = (st["final_kept"] / st["non_empty"] * 100) if st["non_empty"] else 0.0
        lines.append(
            f"| {fname} | {st['raw_lines']} | {st['non_empty']} | "
            f"{st['stage1_dropped']} | {st['stage2_dropped']} | {st['final_kept']} | {rate:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 剔除原因分布",
            "",
            "| 原因代码 | 含义 | 数量 |",
            "| --- | --- | ---: |",
        ]
    )
    reason_desc = {
        "exact_norm": "完全重复（忽略全半角、大小写、空白与标点）",
        "near_jaccard": f"字符 2-gram Jaccard 相似度 >= {args.jaccard}",
        "near_sequence": f"序列相似度 SequenceMatcher >= {args.seq_ratio}（模板换词/加后缀改写）",
        "fragment": "较短截断残句或子集",
        "llm_extension": "LLM 对已有语料的拼接/追加后缀扩写",
        "fragment_replaced": "人工语料中的较短残句被完整版替换",
    }
    for reason, cnt in reason_counts.most_common():
        lines.append(f"| `{reason}` | {reason_desc.get(reason, reason)} | {cnt} |")

    lines.extend(
        [
            "",
            "## 参数与输出文件",
            "",
            f"- 参数：`--jaccard {args.jaccard}`、`--seq-ratio {args.seq_ratio}`、`--human-cont {args.human_cont}`、`--llm-cont {args.llm_cont}`、`--min-cont-grams {args.min_cont_grams}`",
            f"- 去重后语料：`{output_path}`",
            f"- 删除明细日志：`{dropped_path}`",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="中文脏话语料两阶段查重与清洗工具")
    parser.add_argument("--input-dir", type=Path, default=Path("data"), help="原始语料目录（默认 data）")
    parser.add_argument("--output", type=Path, default=Path("data/corpus_dedup.txt"), help="去重合并语料输出路径")
    parser.add_argument("--dropped-log", type=Path, default=Path("data/dedup_dropped.tsv"), help="被删重复明细 TSV 路径")
    parser.add_argument("--report", type=Path, default=Path("data/dedup_report.md"), help="统计报告 Markdown 路径")
    parser.add_argument("--jaccard", type=float, default=0.55, help="2-gram Jaccard 近重复阈值（默认 0.55）")
    parser.add_argument("--seq-ratio", type=float, default=0.68, help="SequenceMatcher 序列相似度阈值（默认 0.68）")
    parser.add_argument("--human-cont", type=float, default=0.85, help="人工语料子串包含阈值（默认 0.85）")
    parser.add_argument("--llm-cont", type=float, default=0.80, help="LLM 语料包含/扩写阈值（默认 0.80）")
    parser.add_argument("--min-cont-grams", type=int, default=12, help="触发包含判定的最小 2-gram 数（默认 12）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exclude = {args.output.name}
    files = discover_files(args.input_dir, DEFAULT_FILE_PRIORITY, exclude)
    if not files:
        raise SystemExit(f"在 {args.input_dir} 下未找到任何 .txt 语料文件。")

    kept, dropped, file_stats = run_dedup(
        files=files,
        llm_files=DEFAULT_LLM_FILES,
        jaccard_thr=args.jaccard,
        seq_thr=args.seq_ratio,
        human_cont_thr=args.human_cont,
        llm_cont_thr=args.llm_cont,
        min_cont_grams=args.min_cont_grams,
    )
    write_outputs(kept, dropped, file_stats, args.output, args.dropped_log, args.report, args)

    total_non_empty = sum(s["non_empty"] for s in file_stats.values())
    print(f"处理完成：{total_non_empty} 条有效语料 -> 保留 {len(kept)} 条，剔除 {len(dropped)} 条。")
    print(f"输出语料：{args.output}")
    print(f"删除明细：{args.dropped_log}")
    print(f"查重报告：{args.report}")


if __name__ == "__main__":
    main()
