#!/usr/bin/env python3
"""校验对话，按 seed_id 分组切分训练集与验证集，并导出批量推理所用的提示文本。

默认只保留 reverse 记录。同一回复可搭配多个不同上文，其他模式额外检查回复近重复。
若存在测试集文件，拒绝与测试集归一化后相同的回复。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import re
from typing import Any

if __package__:
    from .dedup_corpus import char_ngrams, normalize_text
    from .dialogue import BASE_SYSTEM_PROMPT
else:
    from dedup_corpus import char_ngrams, normalize_text
    from dialogue import BASE_SYSTEM_PROMPT


def validate_messages(
    messages: Any,
    min_reply_len: int,
    max_reply_len: int,
) -> tuple[bool, list[str]]:
    """校验 messages 结构，返回 (是否合法, 所有 assistant 回复列表)。"""
    if not isinstance(messages, list) or len(messages) < 2:
        return False, []

    idx = 0
    if isinstance(messages[0], dict) and messages[0].get("role") == "system":
        idx = 1

    conv = messages[idx:]
    if len(conv) < 2 or len(conv) % 2 != 0:
        return False, []

    replies: list[str] = []
    for i, turn in enumerate(conv):
        expected = "user" if i % 2 == 0 else "assistant"
        if not isinstance(turn, dict) or turn.get("role") != expected:
            return False, []
        content = str(turn.get("content", "")).strip()
        if not content:
            return False, []
        if expected == "assistant":
            if len(content) < min_reply_len or len(content) > max_reply_len:
                return False, []
            replies.append(content)

    return True, replies


def load_synth_records(input_paths: list[Path]) -> list[dict[str, Any]]:
    # 优先级：reverse（真实语料锚定） > multiturn > forward
    mode_priority = {"reverse": 0, "multiturn": 1, "forward": 2}
    raw_records: list[dict[str, Any]] = []
    for path in input_paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    obj.setdefault("_source_file", path.name)
                    raw_records.append(obj)
                except json.JSONDecodeError:
                    continue

    raw_records.sort(key=lambda r: mode_priority.get(str(r.get("mode", "forward")), 9))
    return raw_records


def deduplicate_dialogues(
    records: list[dict[str, Any]],
    jaccard_thr: float,
    seq_thr: float,
    max_reverse_per_seed: int,
    min_reply_len: int,
    max_reply_len: int,
    max_same_user: int = 0,
) -> tuple[list[dict[str, Any]], Counter]:
    stats = Counter()
    kept_records: list[dict[str, Any]] = []

    # 记录已保留回复的 (norm, grams, seed_id)
    kept_reply_sigs: list[tuple[str, frozenset[str], str]] = []
    seen_pair_keys: set[str] = set()
    reverse_seed_counts: Counter = Counter()
    same_user_counts: Counter = Counter()

    for rec in records:
        stats["input_total"] += 1
        ok, replies = validate_messages(rec.get("messages"), min_reply_len, max_reply_len)
        if not ok:
            stats["drop_invalid"] += 1
            continue

        mode = str(rec.get("mode", "forward"))
        seed_id = str(rec.get("seed_id") or f"auto_{stats['input_total']}")

        # 构造整段对话精确去重键（避免完全相同的 user+assistant 重复）
        conv_msgs = [m for m in rec["messages"] if m.get("role") != "system"]
        pair_key = "||".join(normalize_text(m["content"]) for m in conv_msgs)
        if not pair_key or pair_key in seen_pair_keys:
            stats["drop_exact_pair"] += 1
            continue

        # reverse 模式下同一真实回复允许配多个不同的 user 触发句（上限 max_reverse_per_seed）
        if mode == "reverse":
            if reverse_seed_counts[seed_id] >= max_reverse_per_seed:
                stats["drop_reverse_cap"] += 1
                continue
            # 极短触发句（“就这？”“你谁啊”）会在很多种子里重复出现，限制同一句 user 的出现次数
            user_norm = normalize_text(next((m["content"] for m in conv_msgs if m.get("role") == "user"), ""))
            if max_same_user > 0 and same_user_counts[user_norm] >= max_same_user:
                stats["drop_same_user_cap"] += 1
                continue
            same_user_counts[user_norm] += 1
            seen_pair_keys.add(pair_key)
            reverse_seed_counts[seed_id] += 1
            # 仅首次记录该 seed 的回复签名，用于过滤后续 forward/multiturn 的雷同生成
            if reverse_seed_counts[seed_id] == 1:
                for rep in replies:
                    rn = normalize_text(rep)
                    if rn:
                        kept_reply_sigs.append((rn, char_ngrams(rn, 2), seed_id))
            kept_records.append(rec)
            stats["kept_reverse"] += 1
            continue

        # forward / multiturn：对每条 assistant 回复做近重复检测
        rep_norms = [normalize_text(r) for r in replies]
        if any(not rn for rn in rep_norms):
            stats["drop_invalid"] += 1
            continue

        is_dup = False
        for rn in rep_norms:
            rg = char_ngrams(rn, 2)
            rlen = len(rg)
            for ex_n, ex_g, _ in kept_reply_sigs:
                if rn == ex_n:
                    is_dup = True
                    stats["drop_exact_reply"] += 1
                    break
                inter = len(rg & ex_g)
                if inter == 0:
                    continue
                jacc = inter / (rlen + len(ex_g) - inter)
                if jacc >= jaccard_thr:
                    is_dup = True
                    stats["drop_near_jaccard"] += 1
                    break
                min_l = min(rlen, len(ex_g))
                if jacc >= 0.25 or (min_l > 0 and inter / min_l >= 0.45):
                    if SequenceMatcher(None, rn, ex_n).ratio() >= seq_thr:
                        is_dup = True
                        stats["drop_near_sequence"] += 1
                        break
            if is_dup:
                break

        if is_dup:
            continue

        seen_pair_keys.add(pair_key)
        for rn in rep_norms:
            kept_reply_sigs.append((rn, char_ngrams(rn, 2), seed_id))
        kept_records.append(rec)
        stats[f"kept_{mode}"] += 1

    stats["kept_total"] = len(kept_records)
    return kept_records, stats


def mix_user_spaces(records: list[dict[str, Any]], prob: float, rng: random.Random) -> int:
    """reverse v2 的 user 端有 67% 用空格断句（提示词要求“可以用空格断句”被执行过头），
    按概率把句中空格换成逗号，让小模型见到两种写法。只改 user 端，回复不动。"""
    n = 0
    if prob <= 0:
        return n
    for rec in records:
        for m in rec.get("messages", []):
            if m.get("role") == "user" and " " in m["content"].strip() and rng.random() < prob:
                m["content"] = re.sub(r"\s+", "，", m["content"].strip())
                n += 1
    return n


def maybe_strip_system_constraints(
    records: list[dict[str, Any]],
    drop_prob: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """按概率将带风格约束的 system prompt 简化为通用提示，兼顾自由对话与条件控制。"""
    out: list[dict[str, Any]] = []
    for rec in records:
        msgs = [dict(m) for m in rec["messages"]]
        if msgs and msgs[0].get("role") == "system" and rng.random() < drop_prob:
            msgs[0]["content"] = BASE_SYSTEM_PROMPT
        out.append(
            {
                "messages": msgs,
                "seed_id": rec.get("seed_id", ""),
                "mode": rec.get("mode", "unknown"),
                "meta": rec.get("meta", {}),
            }
        )
    return out


def group_split(
    records: list[dict[str, Any]],
    val_ratio: float,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按 seed_id 分组切分，保证同一原始种子衍生样本不会同时出现在 train 和 val。"""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        gid = str(rec.get("seed_id") or f"g_{idx}")
        groups[gid].append(rec)

    group_ids = list(groups.keys())
    rng.shuffle(group_ids)

    target_val = max(1, int(round(len(records) * val_ratio))) if len(records) >= 10 else 0
    val_set: list[dict[str, Any]] = []
    train_set: list[dict[str, Any]] = []

    for gid in group_ids:
        if len(val_set) < target_val:
            val_set.extend(groups[gid])
        else:
            train_set.extend(groups[gid])

    rng.shuffle(train_set)
    rng.shuffle(val_set)
    return train_set, val_set


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="清洗、查重并切分 SFT 对话训练集")
    parser.add_argument(
        "--synth-dir",
        type=Path,
        nargs="+",
        default=[Path("data/synth")],
        help="合成 JSONL：目录（读取其下全部 .jsonl）或文件，可给多个（默认 data/synth）",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft"), help="SFT 数据输出目录")
    parser.add_argument("--min-reverse-version", type=int, default=1,
                        help="只用提示词版本不低于此值的 reverse 记录（v1 记录没有 prompt_version 字段，按 1 计）")
    parser.add_argument("--max-same-user", type=int, default=5,
                        help="reverse 模式同一句 user 触发句最多保留几次（0 不限；默认 5）")
    parser.add_argument("--user-space-mix", type=float, default=0.5,
                        help="user 端句中空格按此概率换成逗号（0 不改；默认 0.5）")
    parser.add_argument("--val-ratio", type=float, default=0.08, help="验证集比例（默认 0.08）")
    parser.add_argument("--jaccard", type=float, default=0.55, help="回复 2-gram Jaccard 去重阈值")
    parser.add_argument("--seq-ratio", type=float, default=0.68, help="回复 SequenceMatcher 去重阈值")
    parser.add_argument("--max-reverse-per-seed", type=int, default=3, help="reverse 模式每条原语料最多保留几条触发句")
    parser.add_argument("--min-reply-len", type=int, default=2, help="回复最小字符数")
    parser.add_argument("--max-reply-len", type=int, default=260, help="回复最大字符数")
    parser.add_argument(
        "--drop-system-prob",
        type=float,
        default=0.35,
        help="随机去掉显式风格标签的概率（默认 0.35，兼顾自由对话与风格控制）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--modes", nargs="+", default=["reverse"], choices=["reverse", "forward", "multiturn"],
                        help="保留哪些合成模式（默认只用 reverse：回复是真人语料原文）")
    parser.add_argument("--test-file", type=Path, default=Path("data/splits/human_test.txt"),
                        help="真人测试集：回复与它重合时拒绝构建")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources: set[Path] = set()
    for path in args.synth_dir:
        if path.is_dir():
            sources.update(path.glob("*.jsonl"))
        elif path.is_file():
            sources.add(path)
        else:
            raise SystemExit(f"未找到输入路径 {path}，请检查 --synth-dir。")
    input_files = sorted(sources)
    if not input_files:
        raise SystemExit(f"在 {' '.join(map(str, args.synth_dir))} 下未找到任何 .jsonl 文件，请先运行 scripts/synthesize_dialogues.py。")

    rng = random.Random(args.seed)
    raw_records = load_synth_records(input_files)
    n_all = len(raw_records)
    raw_records = [r for r in raw_records if str(r.get("mode", "forward")) in args.modes]
    if len(raw_records) < n_all:
        print(f"按 --modes {' '.join(args.modes)} 过滤：{n_all} 条 -> {len(raw_records)} 条")
    if args.min_reverse_version > 1:
        n0 = len(raw_records)
        raw_records = [r for r in raw_records if str(r.get("mode")) != "reverse"
                       or int((r.get("meta") or {}).get("prompt_version", 1)) >= args.min_reverse_version]
        print(f"按 --min-reverse-version {args.min_reverse_version} 过滤：{n0} 条 -> {len(raw_records)} 条")
    if args.test_file.exists():
        test_norms = {normalize_text(t) for t in args.test_file.read_text(encoding="utf-8").splitlines() if t.strip()}
        leaked = [m["content"] for r in raw_records for m in r.get("messages", [])
                  if m.get("role") == "assistant" and normalize_text(str(m.get("content", ""))) in test_norms]
        if leaked:
            raise SystemExit(f"有 {len(leaked)} 条回复出现在真人测试集 {args.test_file} 中（例如：{leaked[0][:30]}）。"
                             "这些数据可能是用旧的默认种子 data/corpus_dedup.txt 生成的，请删掉后用 "
                             "data/splits/human_train.txt 重新生成。")
    kept, stats = deduplicate_dialogues(
        raw_records,
        jaccard_thr=args.jaccard,
        seq_thr=args.seq_ratio,
        max_reverse_per_seed=args.max_reverse_per_seed,
        min_reply_len=args.min_reply_len,
        max_reply_len=args.max_reply_len,
        max_same_user=args.max_same_user,
    )
    if not kept:
        raise SystemExit("没有符合条件的对话，请检查输入、模式和版本过滤条件。")
    n_mix = mix_user_spaces(kept, args.user_space_mix, rng)
    stats["user_space_to_comma"] = n_mix
    formatted = maybe_strip_system_constraints(kept, args.drop_system_prob, rng)
    train_rows, val_rows = group_split(formatted, args.val_ratio, rng)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.jsonl"
    val_path = args.output_dir / "val.jsonl"
    prompts_path = args.output_dir / "user_prompts.txt"
    stats_path = args.output_dir / "dataset_stats.json"

    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)

    # 提取去重后的首轮 user 触发句，方便阶段 3 批量生成测试与语料扩充
    seen_u: set[str] = set()
    user_prompts: list[str] = []
    for row in formatted:
        for m in row["messages"]:
            if m["role"] == "user":
                u = m["content"].strip()
                un = normalize_text(u)
                if un and un not in seen_u:
                    seen_u.add(un)
                    user_prompts.append(u)
                break
    prompts_path.write_text("\n".join(user_prompts) + ("\n" if user_prompts else ""), encoding="utf-8", newline="\n")
    # 验证集的触发句：评估微调模型时用它（模型训练时没见过这些对话），避免模型直接背出训练集里配对的回复
    val_prompts = list(dict.fromkeys(
        next(m["content"].strip() for m in row["messages"] if m["role"] == "user") for row in val_rows))
    (args.output_dir / "val_user_prompts.txt").write_text("\n".join(val_prompts) + ("\n" if val_prompts else ""),
                                                          encoding="utf-8", newline="\n")

    summary = {
        "input_files": [str(p) for p in input_files],
        "counts": dict(stats),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "unique_user_prompts": len(user_prompts),
    }
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"SFT 数据构建完成：原始 {stats['input_total']} 条 -> 保留 {stats['kept_total']} 条 "
        f"(train={len(train_rows)}, val={len(val_rows)})，提取独立 user 触发句 {len(user_prompts)} 条。"
    )
    print(f"输出目录：{args.output_dir}")


if __name__ == "__main__":
    main()
