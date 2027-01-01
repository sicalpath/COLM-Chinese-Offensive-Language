#!/usr/bin/env python3
"""使用合并模型或基座与 LoRA 进行交互推理和批量生成。

交互模式支持 /style、/len、/reset 和 /quit。
批量模式默认对照训练语料和已有输出去重。评估时用 --no-dedup 保留重复回复。
"""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
from typing import Any

if __package__:
    from .dedup_corpus import char_ngrams, normalize_text
    from .dialogue import build_system_prompt
else:
    from dedup_corpus import char_ngrams, normalize_text
    from dialogue import build_system_prompt


STYLE_TAGS = ["直白口语", "轻度粗口", "谐音变形", "阴阳反讽", None]
LENGTH_TAGS = ["极短句", "常规单句", "较长反击", None]


def load_model_and_tokenizer(
    model_dir: Path | None,
    base_model: str | None,
    adapter_dir: Path | None,
    load_in_4bit: bool,
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    tok_source = str(adapter_dir or model_dir or base_model)
    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto",
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        model_kwargs["dtype"] = dtype

    if model_dir is not None:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), **model_kwargs)
    else:
        if not base_model or not adapter_dir:
            raise SystemExit("请指定 --model-dir，或者同时指定 --base-model 与 --adapter。")
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
        if len(tokenizer) > base.get_input_embeddings().weight.shape[0]:
            base.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(base, str(adapter_dir))

    model.eval()
    return model, tokenizer


def repetition_options(penalty: float, prompt_len: int, penalize_prompt: bool) -> dict[str, Any]:
    """默认只惩罚回复内部重复的 token，避免历史中的 im_end 压低停止概率。"""
    if penalize_prompt or penalty == 1.0:
        return {"repetition_penalty": penalty}
    from transformers import RepetitionPenaltyLogitsProcessor

    return {
        "repetition_penalty": 1.0,
        "logits_processor": [RepetitionPenaltyLogitsProcessor(penalty, prompt_ignore_length=prompt_len)],
    }


def generate_replies(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    num_return_sequences: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    penalize_prompt: bool = False,
) -> list[str]:
    import torch

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt", return_token_type_ids=False).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    eos_ids = [eid for eid in (tokenizer.eos_token_id,) if isinstance(eid, int) and eid >= 0]
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            **repetition_options(repetition_penalty, prompt_len, penalize_prompt),
            num_return_sequences=num_return_sequences,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )

    replies: list[str] = []
    for seq in outputs:
        gen_tokens = seq[prompt_len:]
        text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        # 若模型意外续写出角色标记则截断
        for marker in ("<|im_end|>", "<|im_start|>", "\nuser:", "\nassistant:"):
            if marker in text:
                text = text.split(marker, 1)[0].strip()
        if text:
            replies.append(text.replace("\n", " ").strip())
    return replies


class LiveDeduplicator:
    """增量查重器：与现有语料库及本轮新生成样本实时比对去重。"""

    def __init__(self, existing_files: list[Path], jaccard_thr: float = 0.55, seq_thr: float = 0.68):
        self.jaccard_thr = jaccard_thr
        self.seq_thr = seq_thr
        self.seen_norms: set[str] = set()
        self.sigs: list[tuple[str, frozenset[str]]] = []

        for path in existing_files:
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                n = normalize_text(line)
                if n and n not in self.seen_norms:
                    self.seen_norms.add(n)
                    self.sigs.append((n, char_ngrams(n, 2)))

    def is_novel_and_register(self, text: str, min_len: int = 2, max_len: int = 220) -> bool:
        s = text.strip()
        if len(s) < min_len or len(s) > max_len:
            return False
        n = normalize_text(s)
        if not n or n in self.seen_norms:
            return False

        g = char_ngrams(n, 2)
        glen = len(g)
        for ex_n, ex_g in self.sigs:
            inter = len(g & ex_g)
            if inter == 0:
                continue
            jacc = inter / (glen + len(ex_g) - inter)
            if jacc >= self.jaccard_thr:
                return False
            min_l = min(glen, len(ex_g))
            if min_l >= 12 and inter / min_l >= 0.82:
                return False
            if jacc >= 0.25 or (min_l > 0 and inter / min_l >= 0.45):
                if SequenceMatcher(None, n, ex_n).ratio() >= self.seq_thr:
                    return False

        self.seen_norms.add(n)
        self.sigs.append((n, g))
        return True


def run_interactive(model: Any, tokenizer: Any, args: argparse.Namespace) -> None:
    style = args.style
    length_tag = args.length
    history: list[dict[str, str]] = [{"role": "system", "content": build_system_prompt(style, length_tag)}]

    print("进入多轮对话测试模式。指令：/style <风格> | /len <长度> | /reset | /quit")
    print(f"当前系统提示：{history[0]['content']}\n")

    while True:
        try:
            user_input = input("User> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出交互模式。")
            break
        if not user_input:
            continue
        if user_input == "/quit":
            break
        if user_input == "/reset":
            history = [{"role": "system", "content": build_system_prompt(style, length_tag)}]
            print("[已重置上下文]")
            continue
        if user_input.startswith("/style"):
            parts = user_input.split(maxsplit=1)
            style = parts[1].strip() if len(parts) > 1 and parts[1].strip() != "none" else None
            history[0]["content"] = build_system_prompt(style, length_tag)
            print(f"[风格已更新] {history[0]['content']}")
            continue
        if user_input.startswith("/len"):
            parts = user_input.split(maxsplit=1)
            length_tag = parts[1].strip() if len(parts) > 1 and parts[1].strip() != "none" else None
            history[0]["content"] = build_system_prompt(style, length_tag)
            print(f"[长度已更新] {history[0]['content']}")
            continue

        history.append({"role": "user", "content": user_input})
        replies = generate_replies(
            model,
            tokenizer,
            history,
            num_return_sequences=1,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            penalize_prompt=args.penalize_prompt,
        )
        reply = replies[0] if replies else "(空回复)"
        print(f"Model> {reply}\n")
        history.append({"role": "assistant", "content": reply})


def run_batch(model: Any, tokenizer: Any, args: argparse.Namespace) -> None:
    if not args.prompt_file.exists():
        raise SystemExit(f"未找到触发句文件：{args.prompt_file}")

    prompts = [line.strip() for line in args.prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(prompts)
    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]

    deduper = LiveDeduplicator(
        existing_files=[args.base_corpus, args.output_corpus],
        jaccard_thr=args.jaccard,
        seq_thr=args.seq_ratio,
    )
    print(f"已载入已有语料索引 {len(deduper.sigs)} 条，待处理触发句 {len(prompts)} 条。")

    args.output_corpus.parent.mkdir(parents=True, exist_ok=True)
    args.output_dialogues.parent.mkdir(parents=True, exist_ok=True)

    total_gen = 0
    total_novel = 0

    with (
        args.output_corpus.open("a", encoding="utf-8", newline="\n") as f_txt,
        args.output_dialogues.open("a", encoding="utf-8", newline="\n") as f_jsonl,
    ):
        for idx, user_msg in enumerate(prompts, 1):
            style = rng.choice(STYLE_TAGS) if args.cycle_styles else args.style
            length_tag = rng.choice(LENGTH_TAGS) if args.cycle_styles else args.length
            sys_prompt = build_system_prompt(style, length_tag)
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ]
            replies = generate_replies(
                model,
                tokenizer,
                messages,
                num_return_sequences=args.samples_per_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                penalize_prompt=args.penalize_prompt,
            )
            for rep in replies:
                total_gen += 1
                if args.no_dedup or deduper.is_novel_and_register(rep):
                    total_novel += 1
                    f_txt.write(rep + "\n")
                    f_jsonl.write(
                        json.dumps(
                            {
                                "messages": [*messages, {"role": "assistant", "content": rep}],
                                "meta": {"style": style, "length": length_tag},
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            f_txt.flush()
            f_jsonl.flush()

            if idx % 20 == 0 or idx == len(prompts):
                yield_rate = (total_novel / total_gen * 100) if total_gen else 0.0
                print(
                    f"进度 {idx}/{len(prompts)} | 累计生成={total_gen} | "
                    f"去重后新增={total_novel} | 有效新增率={yield_rate:.1f}%"
                )

    final_rate = (total_novel / total_gen * 100) if total_gen else 0.0
    print(f"\n批量扩充完成：生成 {total_gen} 条，有效新增 {total_novel} 条（新增率 {final_rate:.1f}%）。")
    print(f"新增纯文本语料：{args.output_corpus}")
    print(f"新增对话 JSONL：{args.output_dialogues}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="微调小模型对话测试与批量语料扩充工具")
    parser.add_argument("--mode", choices=["interactive", "batch"], default="interactive", help="运行模式")
    parser.add_argument("--model-dir", type=Path, default=None, help="已合并的完整模型目录")
    parser.add_argument("--base-model", type=str, default=None, help="基座模型名或路径（与 --adapter 配合）")
    parser.add_argument("--adapter", type=Path, default=None, help="LoRA adapter 目录")
    parser.add_argument("--load-in-4bit", action="store_true", help="4-bit 量化加载推理")
    parser.add_argument("--style", type=str, default=None, help="固定风格标签（如 谐音变形 / 直白口语）")
    parser.add_argument("--length", type=str, default=None, help="固定长度标签（如 极短句 / 常规单句）")
    parser.add_argument("--cycle-styles", action="store_true", help="batch 模式下随机轮换风格与长度标签")
    parser.add_argument("--prompt-file", type=Path, default=Path("data/sft/user_prompts.txt"), help="batch 模式 user 触发句文件")
    parser.add_argument("--base-corpus", type=Path, default=Path("data/splits/human_train.txt"),
                        help="已有语料（避免重复产出）。不要用含真人测试集的文件（如 corpus_dedup.txt），"
                             "否则会按测试集过滤生成结果，评估失真")
    parser.add_argument("--output-corpus", type=Path, default=Path("data/expanded_corpus.txt"), help="新增纯文本语料输出路径")
    parser.add_argument("--output-dialogues", type=Path, default=Path("data/expanded_dialogues.jsonl"), help="新增对话 JSONL 输出路径")
    parser.add_argument("--max-prompts", type=int, default=0, help="batch 模式最多处理多少条 user 触发句（0=全部）")
    parser.add_argument("--samples-per-prompt", type=int, default=3, help="每条 user 触发句采样几条不同回复")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="单条回复最大 token 数")
    parser.add_argument("--temperature", type=float, default=0.95, help="采样温度")
    parser.add_argument("--top-p", type=float, default=0.92, help="top_p")
    parser.add_argument("--repetition-penalty", type=float, default=1.12, help="重复惩罚")
    parser.add_argument("--penalize-prompt", action="store_true", help="复现旧版行为，对提示词也施加重复惩罚")
    parser.add_argument("--jaccard", type=float, default=0.55, help="实时去重 2-gram Jaccard 阈值")
    parser.add_argument("--seq-ratio", type=float, default=0.68, help="实时去重 SequenceMatcher 阈值")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--no-dedup", action="store_true",
                        help="不查重、保留全部生成结果（评估用：查重会删掉背诵训练集的输出，让抄袭率看起来偏低）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer = load_model_and_tokenizer(
        args.model_dir, args.base_model, args.adapter, args.load_in_4bit
    )
    if args.mode == "interactive":
        run_interactive(model, tokenizer, args)
    else:
        run_batch(model, tokenizer, args)


if __name__ == "__main__":
    main()
