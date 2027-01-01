"""比较 ChatML 结束率。只检查新增 token，保留空答、重复、超长和串写样本。"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import re
import statistics

if __package__:
    from .generate_and_expand import build_system_prompt, load_model_and_tokenizer, repetition_options
    from .train_lora import load_jsonl
else:
    from generate_and_expand import build_system_prompt, load_model_and_tokenizer, repetition_options
    from train_lora import load_jsonl


def split_prompts(train, val, count, seed):
    def users(rows):
        return {m["content"] for row in rows for m in row["messages"] if m["role"] == "user"}

    prompts = sorted(users(val) - users(train))
    if not 0 < count < len(prompts):
        raise ValueError("选型与复测都需要独立的上文。")
    selection = random.Random(seed).sample(prompts, count)
    return selection, sorted(set(prompts) - set(selection))


def decode_result(ids, tokenizer):
    eos = tokenizer.eos_token_id
    stopped = eos in ids
    tokens = ids[:ids.index(eos)] if stopped else ids
    raw = tokenizer.decode(tokens, skip_special_tokens=False)
    text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    meta = dict(stop="eos" if stopped else "length", tokens=len(tokens) + int(stopped),
                role_leak=bool(re.search(r"<\||\b(?:user|assistant|system)\b", raw, re.I)))
    return text, meta


def summarize(rows):
    texts = [row["messages"][-1]["content"] for row in rows]
    stopped = sum(r["meta"]["stop"] == "eos" for r in rows)
    n = len(rows)
    return dict(requested=n, stopped=stopped, eos_rate=stopped/n, length=n-stopped,
                empty=texts.count(""), short=sum(0 < len(t) < 5 for t in texts),
                role_leaks=sum(r["meta"]["role_leak"] for r in rows),
                unique=len(set(texts)), median_chars=statistics.median(map(len, texts)))


def generate(base, adapter, users, seed, samples=3, batch_size=8, limit=128, penalize_prompt=False):
    import torch
    from transformers import set_seed

    model, tok = load_model_and_tokenizer(None, base, adapter, False)
    if tok.eos_token != "<|im_end|>" or tok.eos_token_id == tok.pad_token_id:
        raise ValueError("需要 ChatML 结束符和独立的填充符。")
    tok.padding_side = "left"
    set_seed(seed)
    for i in range(0, len(users), batch_size):
        contexts = [[dict(role="system", content=build_system_prompt()), dict(role="user", content=u)]
                    for u in users[i:i+batch_size]]
        prompts = tok.apply_chat_template(contexts, tokenize=False, add_generation_prompt=True)
        x = tok(prompts, padding=True, return_token_type_ids=False, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            y = model.generate(**x, do_sample=True, temperature=0.95, top_k=50, top_p=0.92,
                               **repetition_options(1.12, x.input_ids.shape[1], penalize_prompt),
                               num_return_sequences=samples,
                               eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                               forced_eos_token_id=None, max_new_tokens=limit, use_cache=True)
        for j, seq in enumerate(y[:, x.input_ids.shape[1]:].tolist()):
            text, meta = decode_result(seq, tok)
            meta.update(seed=seed, prompt_index=i+j//samples, sample_index=j%samples)
            yield dict(messages=contexts[j//samples] + [dict(role="assistant", content=text)], meta=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--adapter", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--selection-count", type=int, default=100)
    parser.add_argument("--holdout", action="store_true", help="仅在选定单个适配器后复测剩余上文")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--penalize-prompt", action="store_true", help="复现旧版对整个提示词施加重复惩罚的采样设置")
    args = parser.parse_args()
    if args.holdout and len(args.adapter) != 1:
        parser.error("复测仅接受一个已选定的适配器。")
    if len({p.name for p in args.adapter}) != len(args.adapter):
        parser.error("各适配器的目录名必须不同。")
    train, val = (load_jsonl(args.sft_dir / f"{split}.jsonl") for split in ("train", "val"))
    selection, holdout = split_prompts(train, val, args.selection_count, args.seed)
    users = holdout if args.holdout else selection
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = {}
    for adapter in args.adapter:
        rows = list(generate(args.base_model, adapter, users, args.seed, penalize_prompt=args.penalize_prompt))
        if len(rows) != len(users) * 3:
            raise RuntimeError("采样数量不完整。")
        with (args.output_dir / f"{adapter.name}.jsonl").open("x", encoding="utf-8") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
        results[adapter.name] = summarize(rows)
        print(adapter.name, results[adapter.name], flush=True)
        gc.collect()
    report = dict(seed=args.seed, holdout=args.holdout, prompts=len(users),
                  penalize_prompt=args.penalize_prompt, results=results)
    (args.output_dir / "stopping.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
