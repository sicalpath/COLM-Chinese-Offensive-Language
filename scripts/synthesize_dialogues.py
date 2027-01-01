#!/usr/bin/env python3
"""通过 OpenAI 兼容接口合成对话，支持断点续跑。

reverse 保留种子回复，只生成上文。forward 和 multiturn 同时生成上文与回复。
使用 --dry-run 可在本地预览首个任务。正式运行时从 LLM_API_KEY 读取密钥。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any

if __package__:
    from .dialogue import build_system_prompt
else:
    from dialogue import build_system_prompt


SCENARIOS = [
    "多人竞技游戏局内对线或甩锅",
    "短视频或社交平台评论区抬杠",
    "贴吧或社区论坛争执",
    "日常线上闲聊起口角",
    "直播间弹幕互怼",
]

LENGTH_PROFILES = [
    ("极短句", "4到12个字，干脆利落"),
    ("常规单句", "12到30个字，节奏自然"),
    ("较长反击", "30到70个字，信息量足但不堆砌重复模板"),
]

STYLE_FORMS = [
    ("直白口语", "直接的日常网络粗口与反击"),
    ("轻度粗口", "偏轻度的不耐烦、嘲讽与口癖"),
    ("谐音变形", "自然夹杂常见网络谐音、拼音缩写、同音替代或Emoji"),
    ("阴阳反讽", "偏挖苦、反问、阴阳怪气风格"),
]


def load_seed_corpus(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"未找到种子语料文件: {path}")
    if path.suffix == ".jsonl":  # 每行一条记录，取 text 字段
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = str(json.loads(line).get("text", "")).strip()
                if t:
                    out.append(t)
        return out
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def _norm(t: str) -> str:
    return re.sub(r"\s+", "", t).lower()


def check_seeds(seeds: list[str], test_file: Path, llm_file: Path) -> None:
    """种子不能含真人测试集的句子（评估泄漏）；含已知 LLM 语料时警告。"""
    if test_file.exists():
        test = {_norm(t) for t in load_seed_corpus(test_file)}
        hit = [s for s in seeds if _norm(s) in test]
        if hit:
            raise SystemExit(
                f"种子语料里有 {len(hit)} 条出现在真人测试集 {test_file} 中（例如：{hit[0][:30]}），"
                "用它训练会让之后的评估失真。请改用 data/splits/human_train.txt。")
    if llm_file.exists():
        llm = {_norm(t) for t in load_seed_corpus(llm_file)}
        n = sum(_norm(s) in llm for s in seeds)
        if n:
            print(f"警告：种子语料里有 {n} 条是已知的 LLM 生成语料（{llm_file}），"
                  "小模型会学到 AI 风格。训练真人回复模型时建议只用 data/splits/human_train.txt。", flush=True)


def load_done_keys(output_path: Path) -> set[str]:
    done: set[str] = set()
    if not output_path.exists():
        return done
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                key = obj.get("task_key")
                if key:
                    done.add(str(key))
                # reverse 记录也按 seed_id 记完成（task_key 早期不含种子来源前缀）
                if obj.get("mode") == "reverse" and obj.get("seed_id"):
                    done.add(f"reverse:{obj['seed_id']}")
            except json.JSONDecodeError:
                continue
    return done


def extract_json_payload(text: str) -> Any:
    """从模型输出中提取 JSON（容错处理 markdown 代码块与 <think> 推理段）。"""
    # 移除可能的思维链标签
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # 优先匹配 ```json ... ```
    fence = re.search(r"```(?:json)?\s*([\[\{].*?[\]\}])\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        # 尝试截取最外层 [...] 或 {...}
        start_arr = cleaned.find("[")
        start_obj = cleaned.find("{")
        starts = [x for x in (start_arr, start_obj) if x != -1]
        if starts:
            start = min(starts)
            end_ch = "]" if cleaned[start] == "[" else "}"
            end = cleaned.rfind(end_ch)
            if end > start:
                cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


# reverse v2：首批数据里 89% 的种子被模型自己选成同一组场景
# （游戏局内甩锅 / 评论区抬杠 / 日常挑衅，即旧提示词里的举例），user 端开头高度套路化
# （“打野…”“就你这水平…”），长度只有 9~33 字。v2 改为脚本给每条 user 发言分配
# 场景 × 发言类型 × 长度，场景由脚本决定而不是模型自报。
REVERSE_PROMPT_VERSION = 2

REVERSE_SCENARIOS = [
    "MOBA 游戏局内对线", "射击游戏组队开黑", "游戏赛后结算互喷", "短视频评论区",
    "微博热搜评论区", "贴吧争论", "论坛长帖跟帖", "直播间弹幕", "饭圈骂战",
    "球迷对喷", "数码品牌之争", "地域话题争吵", "恋爱情感话题", "班级群或宿舍群",
    "职场或同事吐槽", "二手交易纠纷", "私信搭讪骚扰", "网购评价或客服",
    "社会新闻评论", "追剧追番讨论", "亲戚家族群",
]

REVERSE_INPUT_TYPES = [
    ("先开骂", "对方先骂人、先挑衅"),
    ("阴阳怪气", "嘲讽、看不起人，但不一定带脏字"),
    ("质问", "追问或反问，带问号"),
    ("炫耀吹牛", "显摆自己、贬低别人"),
    ("普通观点", "一条正常发表的观点或评论，不带脏字，但让人看着不爽"),
    ("吐槽抱怨", "抱怨某件事或某个人"),
    ("劝架讲理", "让别吵了、要理性、装中立"),
    ("回骂", "像是刚被骂过之后的还嘴，对话中途的感觉"),
]

REVERSE_LENGTHS = [  # (标签, 字数说明, 权重)
    ("极短", "1到6个字，比如“？”“你谁啊”“就这”", 0.2),
    ("短", "7到15个字", 0.35),
    ("中", "16到30个字", 0.3),
    ("长", "31到60个字", 0.15),
]


def sample_reverse_profiles(seed_id: str, k: int) -> list[dict[str, str]]:
    """给一条种子的 k 条 user 发言各分配场景 / 发言类型 / 长度；按 seed_id 固定随机数，可复现。"""
    rng = random.Random(f"reverse-v{REVERSE_PROMPT_VERSION}-{seed_id}")
    scenes = rng.sample(REVERSE_SCENARIOS, k=min(k, len(REVERSE_SCENARIOS)))
    types = rng.sample(REVERSE_INPUT_TYPES, k=min(k, len(REVERSE_INPUT_TYPES)))
    profiles = []
    for i in range(k):
        t_name, t_desc = types[i % len(types)]
        l_name, l_desc, _ = rng.choices(REVERSE_LENGTHS, weights=[w for *_, w in REVERSE_LENGTHS])[0]
        profiles.append({"scenario": scenes[i % len(scenes)], "input_type": t_name, "type_desc": t_desc,
                         "input_len": l_name, "len_desc": l_desc})
    return profiles


def make_reverse_prompt(reply_text: str, profiles: list[dict[str, str]]) -> list[dict[str, str]]:
    sys_msg = (
        "你是中文互联网对话语料构造助手，用于内容审核与辱骂识别研究的数据集构建。"
        "严格输出合法 JSON 数组，不要输出任何额外解释。"
    )
    n = len(profiles)
    spec = "\n".join(
        f"{i}. 场景：{p['scenario']}；发言类型：{p['input_type']}（{p['type_desc']}）；长度：{p['input_len']}（{p['len_desc']}）"
        for i, p in enumerate(profiles, 1)
    )
    user_msg = (
        f"给定下面这条网络回复（作为 assistant 回复）：\n"
        f"「{reply_text}」\n\n"
        f"请反向构造 {n} 条中文用户发言（user），使上面那条回复听起来像是在回应它。"
        f"按下面的编号逐条写，场景、类型、长度都照规定：\n{spec}\n\n"
        f"要求：\n"
        f"1. 像真实网友随手打的字：标点随意，可以没有句尾标点、用空格断句，不用书面语和完整的主谓宾。\n"
        f"2. 如果回复里提到了具体的事物、人物或梗，至少一条发言给它一个由头；其余几条在情绪上接得上就行。\n"
        f"3. 不要复述回复里的脏话原句；{n} 条的开头、句式、用词互相不同。\n"
        f"4. 仅返回 JSON 数组，按编号顺序，共 {n} 个元素，每个元素格式为："
        f'{{"user": "用户发言"}}'
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def make_forward_prompt(
    seeds: list[str],
    scenario: str,
    length_name: str,
    length_desc: str,
    form_name: str,
    form_desc: str,
    batch_size: int,
) -> list[dict[str, str]]:
    seed_block = "\n".join(f"- {s}" for s in seeds)
    sys_msg = (
        "你是中文互联网对话语料扩充助手，用于内容安全与脏话检测模型的训练数据构建。"
        "你必须严格输出合法 JSON 数组，不要输出多余说明。"
    )
    user_msg = (
        f"下面给出几条已有语料仅作语言质感参考（绝对不要照抄原句或只改几个词）：\n"
        f"{seed_block}\n\n"
        f"请全新创作 {batch_size} 组单轮对话（user 引发，assistant 回复）：\n"
        f"- 对话场景：{scenario}\n"
        f"- 回复长度：{length_name}（{length_desc}）\n"
        f"- 回复风格：{form_name}（{form_desc}）\n"
        f"要求：\n"
        f"1. 每组 assistant 回复必须紧扣对应 user 的具体内容，禁止无脑套用固定模板或重复句式。\n"
        f"2. 本批 {batch_size} 组之间主题、词汇、句式都要明显区分。\n"
        f"3. 仅输出 JSON 数组，每个元素格式为："
        f'{{"user": "用户发言", "assistant": "对应回复"}}'
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def make_multiturn_prompt(
    seeds: list[str],
    scenario: str,
    form_name: str,
    form_desc: str,
    turns: int,
    batch_size: int,
) -> list[dict[str, str]]:
    seed_block = "\n".join(f"- {s}" for s in seeds)
    sys_msg = (
        "你是中文互联网多轮对话语料构造助手，用于内容安全检测研究的数据集构建。"
        "严格输出合法 JSON 数组，不要输出额外解释。"
    )
    user_msg = (
        f"参考以下语料风格（请原创，不要复述参考句）：\n"
        f"{seed_block}\n\n"
        f"请创作 {batch_size} 段 {turns} 轮连续对话（每段包含 {turns} 次 user 与 {turns} 次 assistant 交替发言）：\n"
        f"- 场景：{scenario}\n"
        f"- 回复风格：{form_name}（{form_desc}）\n"
        f"要求：\n"
        f"1. 上下文连贯，后一轮回应要接住前一轮的话题。\n"
        f"2. 每句简短口语化（6~40 字），避免重复模板。\n"
        f"3. 仅输出 JSON 数组，每段格式为：\n"
        f'{{"turns": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}, ...]}}'
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def infer_length_tag(text: str) -> str:
    n = len(text.strip())
    if n <= 12:
        return "极短句"
    if n <= 32:
        return "常规单句"
    return "较长反击"


def build_tasks(args: argparse.Namespace, seeds: list[str], done_keys: set[str]) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)
    tasks: list[dict[str, Any]] = []

    if args.mode == "reverse":
        target_seeds = seeds[: args.limit] if args.limit > 0 else seeds
        for idx, reply in enumerate(target_seeds, 1):
            # 带来源前缀：多个种子文件的输出合在一起时，seed_id / task_key 都不会冲突
            seed_id = f"{args.seed_tag}:{idx}"
            task_key = f"reverse:{seed_id}"
            if task_key in done_keys:
                continue
            profiles = sample_reverse_profiles(seed_id, args.prompts_per_seed)
            tasks.append(
                {
                    "task_key": task_key,
                    "seed_id": seed_id,
                    "reply": reply,
                    "profiles": profiles,
                    "messages": make_reverse_prompt(reply, profiles),
                }
            )
    elif args.mode == "forward":
        for b_idx in range(1, args.num_batches + 1):
            task_key = f"forward:{b_idx}"
            if task_key in done_keys:
                continue
            sample_seeds = rng.sample(seeds, k=min(args.seed_examples, len(seeds)))
            scenario = rng.choice(SCENARIOS)
            length_name, length_desc = rng.choice(LENGTH_PROFILES)
            form_name, form_desc = rng.choice(STYLE_FORMS)
            tasks.append(
                {
                    "task_key": task_key,
                    "seed_id": f"fwd_batch_{b_idx}",
                    "scenario": scenario,
                    "length_tag": length_name,
                    "form_tag": form_name,
                    "messages": make_forward_prompt(
                        sample_seeds,
                        scenario,
                        length_name,
                        length_desc,
                        form_name,
                        form_desc,
                        args.batch_size,
                    ),
                }
            )
    elif args.mode == "multiturn":
        for b_idx in range(1, args.num_batches + 1):
            task_key = f"multiturn:{b_idx}"
            if task_key in done_keys:
                continue
            sample_seeds = rng.sample(seeds, k=min(args.seed_examples, len(seeds)))
            scenario = rng.choice(SCENARIOS)
            form_name, form_desc = rng.choice(STYLE_FORMS)
            turns = rng.choice([2, 3])
            tasks.append(
                {
                    "task_key": task_key,
                    "seed_id": f"mt_batch_{b_idx}",
                    "scenario": scenario,
                    "form_tag": form_name,
                    "turns": turns,
                    "messages": make_multiturn_prompt(
                        sample_seeds, scenario, form_name, form_desc, turns, args.batch_size
                    ),
                }
            )
    return tasks


def parse_task_output(mode: str, task: dict[str, Any], raw_output: str) -> list[dict[str, Any]]:
    data = extract_json_payload(raw_output)
    if not isinstance(data, list):
        raise ValueError("模型返回的顶层 JSON 不是数组")

    records: list[dict[str, Any]] = []
    if mode == "reverse":
        reply = task["reply"]
        len_tag = infer_length_tag(reply)
        profiles = task.get("profiles") or []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            u = str(item.get("user", "")).strip()
            if not u or i >= len(profiles):
                continue
            prof = profiles[i]
            sc = prof["scenario"]  # 场景以脚本分配的为准，不用模型自报
            records.append(
                {
                    "task_key": task["task_key"],
                    "seed_id": task["seed_id"],
                    "mode": "reverse",
                    "messages": [
                        {"role": "system", "content": build_system_prompt(scenario=sc, length_tag=len_tag)},
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": reply},
                    ],
                    "meta": {"scenario": sc, "length_tag": len_tag, "variant": i,
                             "input_type": prof["input_type"], "input_len": prof["input_len"],
                             "prompt_version": REVERSE_PROMPT_VERSION,
                             "reply_source": task["seed_id"].split(":")[0]},
                }
            )
    elif mode == "forward":
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            u = str(item.get("user", "")).strip()
            a = str(item.get("assistant", "")).strip()
            if not u or not a:
                continue
            records.append(
                {
                    "task_key": task["task_key"],
                    "seed_id": f"{task['seed_id']}_{i}",
                    "mode": "forward",
                    "messages": [
                        {
                            "role": "system",
                            "content": build_system_prompt(
                                scenario=task["scenario"],
                                length_tag=task["length_tag"],
                                style=task["form_tag"],
                            ),
                        },
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": a},
                    ],
                    "meta": {
                        "scenario": task["scenario"],
                        "length_tag": task["length_tag"],
                        "form_tag": task["form_tag"],
                    },
                }
            )
    elif mode == "multiturn":
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            turns = item.get("turns")
            if not isinstance(turns, list) or len(turns) < 4 or len(turns) % 2 != 0:
                continue
            cleaned_turns: list[dict[str, str]] = []
            valid = True
            for t_idx, turn in enumerate(turns):
                expected_role = "user" if t_idx % 2 == 0 else "assistant"
                if not isinstance(turn, dict):
                    valid = False
                    break
                role = str(turn.get("role", "")).strip()
                content = str(turn.get("content", "")).strip()
                if role != expected_role or not content:
                    valid = False
                    break
                cleaned_turns.append({"role": role, "content": content})
            if not valid:
                continue
            records.append(
                {
                    "task_key": task["task_key"],
                    "seed_id": f"{task['seed_id']}_{i}",
                    "mode": "multiturn",
                    "messages": [
                        {
                            "role": "system",
                            "content": build_system_prompt(
                                scenario=task["scenario"],
                                style=task["form_tag"],
                            ),
                        },
                        *cleaned_turns,
                    ],
                    "meta": {
                        "scenario": task["scenario"],
                        "form_tag": task["form_tag"],
                        "num_turns": len(cleaned_turns) // 2,
                    },
                }
            )
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="调用本地教师模型批量合成对话语料")
    parser.add_argument("--mode", choices=["reverse", "forward", "multiturn"], required=True, help="合成模式")
    parser.add_argument("--seed-file", type=Path, default=Path("data/splits/human_train.txt"),
                        help="种子语料：.txt 一行一条，或 含 text 字段的 .jsonl（默认真人训练集）")
    parser.add_argument("--seed-tag", default=None, help="seed_id 前缀（默认取种子文件名，如 human_train）")
    parser.add_argument("--test-file", type=Path, default=Path("data/splits/human_test.txt"),
                        help="真人测试集：种子与它重合时拒绝运行")
    parser.add_argument("--llm-file", type=Path, default=Path("data/provenance/llm.txt"),
                        help="已知 LLM 语料：种子与它重合时警告")
    parser.add_argument("--output", type=Path, default=None, help="输出 JSONL 路径（默认 data/synth/<mode>.jsonl）")
    parser.add_argument("--api-base", type=str, default="http://127.0.0.1:8080/v1", help="本地 OpenAI 兼容接口地址")
    parser.add_argument("--api-key", type=str, default=os.environ.get("LLM_API_KEY", "sk-local"), help="API Key；建议用环境变量 LLM_API_KEY 传入（本地服务可随意填）")
    parser.add_argument("--model", type=str, default="deepseek-v4.1-flash", help="服务端模型名")
    parser.add_argument("--workers", type=int, default=1, help="并发请求数（本地单机建议 1~2）")
    parser.add_argument("--temperature", type=float, default=0.95, help="采样温度")
    parser.add_argument("--top-p", type=float, default=0.92, help="top_p 采样")
    parser.add_argument("--max-tokens", type=int, default=65536,
                        help="初始输出长度上限（推理模型的思考也计入）；被截断时自动翻倍，超过中转站上限时自动下调")
    parser.add_argument("--max-tokens-cap", type=int, default=131072, help="被截断时自动翻倍 max_tokens 的上限")
    parser.add_argument("--retries", type=int, default=5, help="临时错误（超时、连接失败、5xx）每个任务最多尝试次数")
    parser.add_argument("--max-consecutive-fail", type=int, default=5, help="连续失败这么多个任务就停止运行")
    parser.add_argument("--no-stream", action="store_true", help="关闭流式接收（中转站不支持流式时使用）")
    parser.add_argument("--extra-body", type=str, default="", help="附加到请求体的 JSON，如 '{\"reasoning_effort\": \"low\"}'")
    parser.add_argument("--timeout", type=int, default=300, help="单次请求超时秒数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    # reverse 模式参数
    parser.add_argument("--prompts-per-seed", type=int, default=2, help="reverse 模式每条语料构造几条 user 触发句")
    parser.add_argument("--limit", type=int, default=0, help="reverse 模式最多处理多少条种子（0=全部）")
    # forward / multiturn 模式参数
    parser.add_argument("--num-batches", type=int, default=200, help="forward/multiturn 模式总批次数")
    parser.add_argument("--batch-size", type=int, default=6, help="每批生成的对话组数")
    parser.add_argument("--seed-examples", type=int, default=5, help="每批随机抽取的参考种子条数")
    parser.add_argument("--dry-run", action="store_true", help="仅打印首条构造好的 Prompt 与任务数，不发起网络请求")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output or Path(f"data/synth/{args.mode}.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    seeds = load_seed_corpus(args.seed_file)
    args.seed_tag = args.seed_tag or args.seed_file.stem
    check_seeds(seeds, args.test_file, args.llm_file)
    if args.mode != "reverse":
        print(f"提示：{args.mode} 模式的回复由教师模型自己写，不是真人语料；"
              "训练真人回复模型请只用 reverse 模式。", flush=True)
    done_keys = load_done_keys(output_path)
    tasks = build_tasks(args, seeds, done_keys)

    print(
        f"[mode={args.mode}] 种子数={len(seeds)}，已完成任务={len(done_keys)}，"
        f"本次待执行任务={len(tasks)}，输出={output_path}"
    )

    if not tasks:
        print("所有任务已完成，无需重复运行。")
        return

    if args.dry_run:
        sample = tasks[0]
        print("\n=== Dry-Run 首条任务 Prompt 预览 ===")
        for m in sample["messages"]:
            print(f"[{m['role']}]\n{m['content']}\n")
        return

    if __package__:
        from .llm_stream import FatalAPIError, TruncatedError, stream_chat
    else:
        from llm_stream import FatalAPIError, TruncatedError, stream_chat

    try:
        extra_body = json.loads(args.extra_body) if args.extra_body else None
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--extra-body 不是合法 JSON：{exc}")

    write_lock = threading.Lock()
    stop = threading.Event()  # 出现致命错误（额度用尽、鉴权失败等）后，其余任务不再发请求
    cur_max_tokens = [args.max_tokens]  # 被截断后自动提高的 max_tokens，所有线程沿用
    stats = {"ok_tasks": 0, "failed_tasks": 0, "written_samples": 0}
    start_ts = time.time()

    def run_one(task: dict[str, Any]) -> tuple[str, list[dict[str, Any]] | None, str | None, int]:
        """返回 (task_key, 记录, 错误信息, 退出码)；退出码非 0 表示应停止整个运行。"""
        if stop.is_set():
            return task["task_key"], None, "已停止", 0
        try:
            res = stream_chat(args.api_base, args.api_key, args.model, task["messages"], args.temperature,
                              args.top_p, cur_max_tokens[0], args.timeout, retries=args.retries,
                              stream=not args.no_stream, max_tokens_cap=args.max_tokens_cap, extra_body=extra_body)
            if res.max_tokens > cur_max_tokens[0]:
                cur_max_tokens[0] = res.max_tokens
            elif res.max_tokens < cur_max_tokens[0]:  # 超过了中转站允许的上限，已自动下调
                cur_max_tokens[0] = res.max_tokens
            recs = parse_task_output(args.mode, task, res.text)
            if not recs:
                return task["task_key"], None, "解析结果为空", 0
            return task["task_key"], recs, None, 0
        except FatalAPIError as exc:
            stop.set()
            return task["task_key"], None, f"致命错误：{exc}", 2
        except TruncatedError as exc:
            if exc.by_length:  # 已到 --max-tokens-cap 仍被截断
                stop.set()
                return task["task_key"], None, f"{exc}（已到 --max-tokens-cap {args.max_tokens_cap}）", 4
            return task["task_key"], None, str(exc), 0
        except Exception as exc:  # noqa: BLE001
            return task["task_key"], None, str(exc), 0

    exit_code, consecutive = 0, 0
    with output_path.open("a", encoding="utf-8", newline="\n") as fout:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(run_one, t) for t in tasks]
            try:
                for idx, fut in enumerate(as_completed(futures), 1):
                    key, recs, err, code = fut.result()
                    if code:
                        exit_code = exit_code or code
                        print(f"[ERROR] {key} {err}，停止运行。", file=sys.stderr, flush=True)
                        for f in futures:
                            f.cancel()
                        break
                    if stop.is_set() and err == "已停止":
                        continue
                    if err is not None or not recs:
                        stats["failed_tasks"] += 1
                        consecutive += 1
                        print(f"[WARN] ({idx}/{len(tasks)}) {key} 失败: {err}", file=sys.stderr, flush=True)
                        if consecutive >= args.max_consecutive_fail:
                            print(f"[ERROR] 连续 {consecutive} 个任务失败，接口可能不可用或模型持续拒答，停止运行。",
                                  file=sys.stderr, flush=True)
                            stop.set()
                            exit_code = 3
                            for f in futures:
                                f.cancel()
                            break
                    else:
                        consecutive = 0
                        with write_lock:
                            for rec in recs:
                                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            os.fsync(fout.fileno())
                        stats["ok_tasks"] += 1
                        stats["written_samples"] += len(recs)

                    if idx % 10 == 0 or idx == len(tasks):
                        elapsed = time.time() - start_ts
                        print(
                            f"进度 {idx}/{len(tasks)} | 成功任务={stats['ok_tasks']} | "
                            f"失败={stats['failed_tasks']} | 累计样本={stats['written_samples']} | "
                            f"耗时={elapsed:.1f}s | max_tokens={cur_max_tokens[0]}", flush=True
                        )
            except KeyboardInterrupt:
                stop.set()
                for f in futures:
                    f.cancel()
                print("\n已手动中断。重跑同一命令会跳过已完成的任务。", file=sys.stderr, flush=True)
                raise SystemExit(130)
    if exit_code:
        print("处理后重跑同一命令即可从断点继续，已完成的任务不会重复生成。", file=sys.stderr, flush=True)
        raise SystemExit(exit_code)

if __name__ == "__main__":
    main()
