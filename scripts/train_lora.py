#!/usr/bin/env python3
"""使用 ChatML 格式做 LoRA 微调，只对 assistant 回复和结束符计算损失。

支持 --load-in-4bit 量化训练、--merge-output 合并权重和 --merge-only 单独合并。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


CHATML_TOKENS = ("<|im_start|>", "<|im_end|>")
CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\n' }}"
    "{% endif %}"
)

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def setup_tokenizer(tokenizer: Any) -> bool:
    """确保 tokenizer 具备 ChatML 特殊 token、模板与 pad_token；返回是否新增了词表 token。"""
    added = False
    vocab = tokenizer.get_vocab()
    special_to_add = [tok for tok in CHATML_TOKENS if tok not in vocab]
    if special_to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": special_to_add})
        added = True

    # 一律覆盖为纯 ChatML：训练时 encode_dialogue_assistant_only 手工拼的就是这个格式。
    # 基座自带的模板会和训练格式对不上：Qwen2.5 的模板在没有 system 时会插入默认的
    # “You are Qwen...” system；Qwen3 的模板带 <think> 处理。保存的 tokenizer 带上这个
    # 模板，generate_and_expand.py 推理时 apply_chat_template 就和训练一致。
    tokenizer.chat_template = CHATML_TEMPLATE

    # Qwen Base 默认 eos 可能是 <|endoftext|>，对话微调统一以 <|im_end|> 作为回复结束符
    if "<|im_end|>" in tokenizer.get_vocab():
        tokenizer.eos_token = "<|im_end|>"

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"
    return added


def chatml_trainable_tokens(model: Any, tokenizer: Any) -> list[int] | dict[str, list[int]]:
    """共享权重时由 PEFT 同步输出层，独立输出层需要显式指定两处。"""
    ids = tokenizer.convert_tokens_to_ids(list(CHATML_TOKENS))
    if len(set(ids)) != 2 or ids[1] != tokenizer.eos_token_id or any(
        tokenizer.encode(token, add_special_tokens=False) != [idx]
        for token, idx in zip(CHATML_TOKENS, ids)
    ):
        raise ValueError("ChatML 边界必须是两个独立 token，且 im_end 必须与 EOS 一致。")
    if model.config.tie_word_embeddings:
        return ids
    return {"embed_tokens": ids, "lm_head": ids}


def encode_dialogue_assistant_only(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_length: int,
) -> dict[str, list[int]]:
    """
    将单轮/多轮对话编码为 ChatML token 序列，并仅对 assistant 回复（含结束符）计算 loss。
    不依赖特定版本 TRL 的 collator API，跨版本稳定可靠。
    """
    input_ids: list[int] = []
    labels: list[int] = []

    for msg in messages:
        role = msg["role"].strip()
        content = msg["content"].strip()
        prefix_ids = tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body_ids = tokenizer.encode(f"{content}<|im_end|>\n", add_special_tokens=False)

        input_ids.extend(prefix_ids)
        input_ids.extend(body_ids)

        if role == "assistant":
            labels.extend([-100] * len(prefix_ids))
            labels.extend(body_ids)
        else:
            labels.extend([-100] * (len(prefix_ids) + len(body_ids)))

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


@dataclass
class CausalLMDataCollator:
    pad_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def sync_model_special_tokens(model: Any, tokenizer: Any) -> None:
    """同步 model.config 与 generation_config 的 eos/pad token_id，避免合并或推理时沿用旧停止符。"""
    if tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.eos_token_id = tokenizer.eos_token_id
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.pad_token_id = tokenizer.pad_token_id


def merge_adapter(base_model_name: str, adapter_dir: Path, merge_output: Path, dtype: Any) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"正在合并权重：{base_model_name} + {adapter_dir} -> {merge_output}")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if len(tokenizer) > base_model.get_input_embeddings().weight.shape[0]:
        base_model.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = model.merge_and_unload()
    sync_model_special_tokens(merged, tokenizer)
    merge_output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merge_output, safe_serialization=True)
    tokenizer.save_pretrained(merge_output)
    print(f"合并完成：{merge_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="轻量对话小模型 LoRA 微调脚本")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base", help="基座模型名或本地路径")
    parser.add_argument("--train-file", type=Path, default=Path("data/sft/train.jsonl"), help="训练集 JSONL")
    parser.add_argument("--val-file", type=Path, default=Path("data/sft/val.jsonl"), help="验证集 JSONL")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen3-4b-lora"), help="LoRA 输出目录")
    parser.add_argument("--merge-output", type=Path, default=None, help="可选：训练后合并完整权重到该目录")
    parser.add_argument("--merge-only", action="store_true", help="跳过训练，直接合并已有 LoRA 权重")
    parser.add_argument("--max-length", type=int, default=512, help="单条对话最大 token 长度")
    parser.add_argument("--epochs", type=float, default=2.0, help="训练轮数（建议 1.5~2.5，防过拟合）")
    parser.add_argument("--batch-size", type=int, default=4, help="单卡 micro batch size")
    parser.add_argument("--grad-accum", type=int, default=4, help="梯度累积步数（等效 batch = batch*accum）")
    parser.add_argument("--lr", type=float, default=1e-4, help="学习率（Base 模型 LoRA 推荐 5e-5 ~ 1.5e-4）")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="学习率预热比例")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="权重衰减")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA 秩 r")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--load-in-4bit", action="store_true", help="开启 4-bit QLoRA（仅推荐显存紧张的 NVIDIA 卡）")
    parser.add_argument("--no-grad-ckpt", action="store_true", help="关闭 gradient checkpointing")
    parser.add_argument("--save-steps", type=int, default=10, help="保存与验证间隔步数")
    parser.add_argument("--keep-adapters", action="store_true",
                        help="保留每次验证的适配器用于生成评估，省略优化器等续训状态")
    parser.add_argument("--logging-steps", type=int, default=10, help="日志打印间隔步数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    if args.merge_only:
        if not args.merge_output:
            raise SystemExit("使用 --merge-only 时必须指定 --merge-output。")
        merge_adapter(args.model, args.output_dir, args.merge_output, compute_dtype)
        return

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)

    if not args.train_file.exists():
        raise SystemExit(f"未找到训练集 {args.train_file}，请先运行 scripts/build_sft_dataset.py。")

    print(f"加载分词器：{args.model} | 精度：{compute_dtype} | 4-bit：{args.load_in_4bit}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    added_tokens = setup_tokenizer(tokenizer)

    def encode_file(path: Path) -> list[dict[str, list[int]]]:
        samples = []
        for row in load_jsonl(path):
            sample = encode_dialogue_assistant_only(row["messages"], tokenizer, args.max_length)
            if sample["labels"].count(tokenizer.eos_token_id) != sum(
                message["role"].strip() == "assistant" for message in row["messages"]
            ):
                raise ValueError(f"{path} 第 {len(samples) + 1} 条助手结束符缺失或重复，请检查长度和内容。")
            if any(label != -100 for label in sample["labels"]):
                samples.append(sample)
        return samples

    train_ds = encode_file(args.train_file)
    if not train_ds:
        raise SystemExit("没有包含有效 assistant 标签的训练样本，请检查训练集和 --max-length。")
    val_ds = encode_file(args.val_file) if args.val_file and args.val_file.exists() else []

    print(f"有效训练样本：{len(train_ds)} | 验证样本：{len(val_ds)}")

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto",
    }
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        model_kwargs["dtype"] = compute_dtype

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if added_tokens and len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    sync_model_special_tokens(model, tokenizer)
    model.config.use_cache = False

    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_grad_ckpt)
    elif not args.no_grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=DEFAULT_TARGET_MODULES,
        trainable_token_indices=chatml_trainable_tokens(model, tokenizer),
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=None if args.keep_adapters else 3,
        save_only_model=args.keep_adapters,
        bf16=use_bf16,
        fp16=(torch.cuda.is_available() and not use_bf16),
        optim="adamw_torch",
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        eval_strategy="steps" if val_ds else "no",
        eval_steps=args.save_steps,
        load_best_model_at_end=bool(val_ds),
        metric_for_best_model="eval_loss" if val_ds else None,
    )

    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds or None,
        data_collator=CausalLMDataCollator(pad_token_id=tokenizer.pad_token_id),
    )

    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"LoRA 微调完成，已保存至：{args.output_dir}")

    if args.merge_output:
        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        merge_adapter(args.model, args.output_dir, args.merge_output, compute_dtype)


if __name__ == "__main__":
    main()
