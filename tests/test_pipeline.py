"""离线验证公开数据和对话构建流程。"""

import json
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from scripts.dedup_corpus import normalize_text
from scripts.dialogue import BASE_SYSTEM_PROMPT, build_system_prompt
from scripts.evaluate_stopping import decode_result, split_prompts, summarize
from scripts.generate_and_expand import repetition_options
from scripts.synthesize_dialogues import parse_task_output
from scripts.train_lora import chatml_trainable_tokens, encode_dialogue_assistant_only


ROOT = Path(__file__).resolve().parents[1]


class ReleasedDataTests(unittest.TestCase):
    def test_training_data(self):
        def lines(name):
            return (ROOT / "data" / name).read_text(encoding="utf-8").splitlines()

        seeds = lines("splits/human_train.txt")
        test = lines("splits/human_test.txt")
        self.assertEqual((len(seeds), len(test)), (822, 205))
        self.assertTrue(set(map(normalize_text, seeds)).isdisjoint(map(normalize_text, test)))
        groups, prompts = {}, {}
        for split, expected in (("train", 2071), ("val", 230)):
            rows = lines(f"sft/{split}.jsonl")
            self.assertEqual(len(rows), expected)
            groups[split], prompts[split] = set(), set()
            for number, line in enumerate(rows, 1):
                with self.subTest(split=split, line=number):
                    row = json.loads(line)
                    messages = row["messages"]
                    self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant"])
                    self.assertTrue(all(m["content"].strip() for m in messages))
                    self.assertEqual(row["mode"], "reverse")
                    source, index = row["seed_id"].split(":")
                    self.assertEqual(source, "human_train")
                    self.assertTrue(1 <= int(index) <= len(seeds))
                    reply = messages[-1]["content"]
                    self.assertTrue(reply == seeds[int(index) - 1])
                    self.assertNotRegex(reply, r"[@＠]")
                    groups[split].add(normalize_text(reply))
                    prompts[split].add(messages[1]["content"])

        self.assertEqual((len(groups["train"]), len(groups["val"])), (741, 81))
        self.assertTrue(groups["train"].isdisjoint(groups["val"]))
        self.assertEqual(len(prompts["train"] & prompts["val"]), 5)
        self.assertTrue(prompts["val"] == set(lines("sft/val_user_prompts.txt")))
        pool = {normalize_text(t) for t in prompts["train"] | prompts["val"]}
        self.assertTrue(pool - {""} == set(map(normalize_text, lines("sft/user_prompts.txt"))))


    def test_generated_samples(self):
        data = ROOT / "data"
        path = data / "samples/colm-1000"
        texts = path.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
        rows = path.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual((len(rows), len(texts)), (1000, 1000))
        normalized = set(map(normalize_text, texts))
        self.assertEqual(len(normalized), 1000)
        for split in ("train", "test"):
            seeds = (data / f"splits/human_{split}.txt").read_text(encoding="utf-8")
            self.assertTrue(normalized.isdisjoint(map(normalize_text, seeds.splitlines())))
        for i, (line, text) in enumerate(zip(rows, texts), start=1):
            with self.subTest(sample=i):
                item = json.loads(line)
                meta = item["meta"]
                self.assertTrue(item["messages"][-1]["content"] == text)
                self.assertTrue(meta["synthetic"])
                self.assertEqual(meta["step"], 110)
                self.assertIn(meta["stop"], ("eos", "length"))
                self.assertEqual(meta["sentence_trimmed"], len(text) < meta["raw_characters"])
                if meta["stop"] == "length":
                    self.assertIn(text[-1], "。！？!?")


class PipelineTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "需要推理依赖")
    def test_repetition_penalty_excludes_prompt_eos(self):
        import torch

        opts = repetition_options(1.12, prompt_len=4, penalize_prompt=False)
        self.assertEqual(opts["repetition_penalty"], 1.0)
        process, = opts["logits_processor"]
        # 左侧填充的历史含结束符 9，新回复只出现了 3。
        sequence = torch.tensor([[0, 9, 2, 9, 3]])
        logits = torch.ones(1, 10)
        scores = process(sequence, logits)
        self.assertEqual(scores[0, 9].item(), 1.0)
        self.assertAlmostEqual(scores[0, 3].item(), 1 / 1.12)
        self.assertEqual(repetition_options(1.12, 4, True), {"repetition_penalty": 1.12})

    @unittest.skipUnless(all(find_spec(name) for name in ("torch", "peft", "transformers")),
                         "需要完整的训练依赖")
    def test_tied_chatml_rows_survive_reload(self):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM

        config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=8, tie_word_embeddings=True)
        model = Qwen3ForCausalLM(config)
        with torch.no_grad():
            weight = model.get_input_embeddings().weight
            weight[12].copy_(weight[11])
        original = {k: v.detach().clone() for k, v in model.state_dict().items()}
        adapter = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", target_modules=["q_proj"],
                                                  r=2, trainable_token_indices=[11, 12]))
        # 用固定隐向量单独验证输出层梯度，避免输入侧更新掩盖权重共享问题。
        h = torch.ones(1, config.hidden_size)
        optimizer = torch.optim.SGD(adapter.parameters(), lr=0.01)
        before = adapter.get_output_embeddings()(h)
        self.assertEqual(before[0, 11].item(), before[0, 12].item())
        torch.nn.functional.cross_entropy(before, torch.tensor([12])).backward()
        optimizer.step()
        after = adapter.get_output_embeddings()(h).detach()
        self.assertGreater(after[0, 12], after[0, 11])
        with tempfile.TemporaryDirectory() as tmp:
            adapter.save_pretrained(tmp, save_embedding_layers=False)
            base = Qwen3ForCausalLM(config)
            base.load_state_dict(original)
            loaded = PeftModel.from_pretrained(base, tmp)
            torch.testing.assert_close(loaded.get_output_embeddings()(h), after)
            ids = torch.tensor([11, 12])
            torch.testing.assert_close(loaded.get_input_embeddings()(ids), loaded.get_output_embeddings().weight[ids])

    def test_chatml_trainable_tokens(self):
        ids = {"<|im_start|>": 11, "<|im_end|>": 12}
        tok = SimpleNamespace(eos_token_id=12,
                              convert_tokens_to_ids=lambda names: [ids[n] for n in names],
                              encode=lambda s, add_special_tokens: [ids[s]])
        model = SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=True))
        self.assertEqual(chatml_trainable_tokens(model, tok), [11, 12])
        model.config.tie_word_embeddings = False
        self.assertEqual(chatml_trainable_tokens(model, tok), {"embed_tokens": [11, 12], "lm_head": [11, 12]})
        tok.eos_token_id = 13
        with self.assertRaises(ValueError):
            chatml_trainable_tokens(model, tok)

    def test_stopping_counts_unfiltered_outputs(self):
        def decode(ids, skip_special_tokens):
            tokens = {1: "你好。", 2: "<|im_start|>", 3: "user", 4: "填充"}
            return "".join(tokens[i] for i in ids if not (skip_special_tokens and i == 2))

        tok = SimpleNamespace(eos_token_id=9, decode=decode)
        rows = []
        for ids in ([1, 9, 4], [1], [9, 4, 4], [2, 3, 9], [1, 9]):
            text, meta = decode_result(ids, tok)
            rows.append(dict(messages=[dict(content=text)], meta=meta))
        stats = summarize(rows)
        self.assertEqual(rows[0]["messages"][0]["content"], "你好。")
        self.assertEqual(rows[0]["meta"]["tokens"], 2)
        self.assertEqual((stats["requested"], stats["stopped"], stats["length"]), (5, 4, 1))
        self.assertEqual((stats["empty"], stats["role_leaks"], stats["eos_rate"]), (1, 1, .8))

    def test_stopping_prompt_split(self):
        def rows(prompts):
            return [dict(messages=[dict(role="user", content=s)]) for s in prompts]

        args = (rows("AB"), rows("BCCDEF"), 2, 42)
        picked, remaining = split_prompts(*args)
        self.assertEqual((picked, remaining), split_prompts(*args))
        self.assertTrue(set(picked).isdisjoint(remaining))
        self.assertEqual(set(picked + remaining), set("CDEF"))

    def test_reverse_preserves_reply(self):
        task = {
            "task_key": "reverse:demo:1",
            "seed_id": "demo:1",
            "reply": "六点见。",
            "profiles": [{"scenario": "约时间", "input_type": "提问", "input_len": "短"}],
        }
        rows = parse_task_output("reverse", task, '[{"user":"几点见？","assistant":"五点。"}]')
        system, user, reply = rows[0]["messages"]
        self.assertEqual(system["content"], build_system_prompt(length_tag="极短句", scenario="约时间"))
        self.assertEqual(user["content"], "几点见？")
        self.assertEqual(reply["content"], task["reply"])
        self.assertEqual(build_system_prompt(), BASE_SYSTEM_PROMPT)

    def test_assistant_only_loss(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(map(ord, text))

        messages = [{"role": "user", "content": "几点见？"}, {"role": "assistant", "content": "六点见。"}]
        encoded = encode_dialogue_assistant_only(messages, Tokenizer(), 256)
        target = "六点见。<|im_end|>\n"
        labels = encoded["labels"]
        self.assertEqual(labels, [-100] * (len(encoded["input_ids"]) - len(target)) + list(map(ord, target)))

    def test_split_and_held_out_reply(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            records = [
                {
                    "mode": "reverse", "seed_id": f"demo:{i}",
                    "messages": [
                        {"role": "user", "content": f"第{i}场{question}"},
                        {"role": "assistant", "content": f"{i}点开始。"},
                    ],
                }
                for i in range(1, 9) for question in ("几点？", "什么时候开始？")
            ]
            source = work / "input.jsonl"
            source.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
            cmd = [sys.executable, ROOT / "scripts/build_sft_dataset.py", "--synth-dir", source,
                   "--test-file", "held_out.txt", "--output-dir", "sft"]
            subprocess.run(cmd, cwd=work, capture_output=True, check=True)

            def seeds(split):
                rows = (work / "sft" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
                return {json.loads(row)["seed_id"] for row in rows}

            train, val = seeds("train"), seeds("val")
            self.assertTrue(train and val and train.isdisjoint(val))
            self.assertEqual(len(train | val), 8)
            (work / "held_out.txt").write_text("１点开始！\n", encoding="utf-8")
            result = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("真人测试集", result.stderr)
