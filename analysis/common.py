"""语料加载、归一化和近重复聚类工具。

- 文本加载：支持 .txt（一行一条）与 synthesize_dialogues.py 输出的 .jsonl（取最后一条 assistant 回复）。
- 归一化与字符 n-gram：与 dedup_corpus.py 保持一致，保证分析口径与查重口径相同。
- 近重复聚类：用于交叉验证时按簇分组，避免近重复样本跨折泄漏导致可检测性被高估。
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path


def normalize_text(text: str) -> str:
    """NFKC + 小写 + 去空白/标点/控制字符（与 dedup_corpus.py 一致）。"""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in text if unicodedata.category(ch)[0] not in ("Z", "C", "P"))


def strip_surface(text: str) -> str:
    """更激进的“去表层”归一化：在 normalize_text 基础上再去掉 Emoji/符号（类别 S*）。

    用于检验“可区分性是否只来自标点、空格、Emoji 等表层书写习惯”。
    """
    return "".join(ch for ch in normalize_text(text) if unicodedata.category(ch)[0] != "S")


def char_ngrams(text: str, n: int = 2) -> frozenset[str]:
    if len(text) < n:
        return frozenset({text})
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def load_texts(path: Path) -> list[str]:
    """读取语料：.txt 每行一条；.jsonl 取 text 字段，或 messages 中最后一条 assistant 内容。"""
    path = Path(path)
    out: list[str] = []
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if isinstance(rec.get("text"), str):
                    if rec["text"].strip():
                        out.append(rec["text"].strip())
                    continue
                msgs = rec.get("messages") or []
                replies = [m.get("content", "") for m in msgs if m.get("role") == "assistant"]
                if replies and replies[-1].strip():
                    out.append(replies[-1].strip())
    else:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.replace("\r", "").replace("\t", " ").strip()
                if line:
                    out.append(line)
    return out


def exact_dedup(texts: list[str]) -> list[str]:
    """按 normalize_text 精确去重，保留首次出现顺序。"""
    seen: set[str] = set()
    out = []
    for t in texts:
        k = normalize_text(t)
        if k and k not in seen:
            seen.add(k)
            out.append(t)
    return out


def near_dup_clusters(texts: list[str], thr: float = 0.5) -> list[int]:
    """用 2-gram Jaccard >= thr 做单链接聚类（并查集），返回每条文本的簇 id。"""
    grams = [char_ngrams(normalize_text(t), 2) for t in texts]
    parent = list(range(len(texts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if jaccard(grams[i], grams[j]) >= thr:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    return [find(i) for i in range(len(texts))]


def parse_set_args(items: list[str]) -> dict[str, list[Path]]:
    """解析 --set name=path1,path2 形式的参数。"""
    sets: dict[str, list[Path]] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--set 参数格式应为 name=path[,path...]：{item}")
        name, paths = item.split("=", 1)
        sets[name] = [Path(p) for p in paths.split(",") if p]
    return sets


def load_sets(set_args: list[str]) -> dict[str, list[str]]:
    sets = {}
    for name, paths in parse_set_args(set_args).items():
        texts: list[str] = []
        for p in paths:
            texts.extend(load_texts(p))
        sets[name] = exact_dedup(texts)
    return sets


def rng_sample(items: list, k: int, rng: random.Random) -> list:
    return items if k >= len(items) else rng.sample(items, k)


EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U0001F900-\U0001F9FF]"
)
