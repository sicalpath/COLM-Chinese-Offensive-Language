"""流式调用 OpenAI 兼容接口，并在终端显示实时进度（已接收字数、思考字数、耗时、重试情况）。

- 默认使用 stream=True（SSE），边接收边刷新同一行进度；
- 服务端不支持流式（返回普通 JSON）时自动按非流式解析；
- 输出不是终端（被重定向到文件）时，改为每 15 秒打印一行，避免日志里堆满刷新字符。

异常分三类：
  FatalAPIError   重试没有意义，调用方应立即停止整个运行：
                  429（额度用尽）、401/403（key 无效）、402（欠费）、400/404/413/422（参数或模型名错误），
                  以及 HTTP 200 但响应体里是这几类错误（中转站常见）
  TruncatedError  输出被截断（finish_reason=length，或流式响应没有正常结束），会重试；
                  因长度上限被截断时，下一次尝试自动把 max_tokens 翻倍（不超过 max_tokens_cap）。
                  推理模型的思考内容也计入 max_tokens，思考阶段就用完上限时会单独提示
  其他异常         连接失败、超时、5xx 等临时故障，按指数退避 + 随机抖动重试
"""

from __future__ import annotations

import json
import random
import re
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass

import requests

FATAL_STATUS = {
    400: "请求参数错误（检查 --model、--max-tokens 等参数）",
    401: "API key 无效或未设置（检查 LLM_API_KEY）",
    402: "账户欠费",
    403: "无权限（key 无效，或该 key 不能调用这个模型）",
    404: "接口地址或模型名不存在（检查 --api-base、--model）",
    413: "请求内容过大",
    422: "请求参数错误",
    429: "额度用尽（429）",
}
QUOTA_HINTS = ("quota", "insufficient", "balance", "credit", "额度", "余额", "欠费", "rate limit", "rate_limit")
AUTH_HINTS = ("invalid api key", "invalid_api_key", "unauthorized", "无效的令牌", "令牌", "authentication")


class FatalAPIError(RuntimeError):
    """重试无意义的错误：调用方应停止整个运行。"""


class MaxTokensTooLarge(RuntimeError):
    """服务端拒绝了过大的 max_tokens（400 且错误信息与 max_tokens / 上下文长度有关）。limit 为解析出的上限。"""

    def __init__(self, msg: str, limit: int | None):
        super().__init__(msg)
        self.limit = limit


MAX_TOKENS_HINTS = ("max_tokens", "max_completion_tokens", "max_output_tokens", "maximum context",
                    "context length", "context_length", "context window")


def _parse_token_limit(msg: str, requested: int) -> int | None:
    """从错误信息里尽量解析出允许的 max_tokens 上限。"""
    m = re.search(r"\[\s*1\s*,\s*(\d+)\s*\]", msg)                      # valid range ... [1, 8192]
    if m:
        return int(m.group(1))
    m = re.search(r"at most (\d+)", msg)                                 # supports at most 16384 completion tokens
    if m:
        return int(m.group(1))
    m = re.search(r"maximum context length is (\d+).*?(\d+) in the messages", msg, re.S)
    if m:                                                                # 上下文长度超限：上限 = 上下文 - 输入
        return max(0, int(m.group(1)) - int(m.group(2)) - 64)
    m = re.search(r"(?:max_tokens|max_completion_tokens|max_output_tokens)[^\d]{0,60}?(?:<=|≤|不超过|最大|maximum(?: value)? (?:is|of))\s*(\d{3,})", msg)
    if m:
        return int(m.group(1))
    return None


class TruncatedError(RuntimeError):
    """输出被截断或流式响应未正常结束。by_length=True 表示达到 max_tokens 上限。"""

    def __init__(self, msg: str, by_length: bool = False, reasoning_chars: int = 0, content_chars: int = 0):
        super().__init__(msg)
        self.by_length = by_length
        self.reasoning_chars = reasoning_chars
        self.content_chars = content_chars


def _length_error(reasoning: int, content: int, max_tokens: int) -> TruncatedError:
    if reasoning and not content:
        msg = f"思考阶段就用完了长度上限（max_tokens={max_tokens}，思考 {reasoning} 字，正文 0 字）"
    else:
        msg = f"输出达到长度上限被截断（max_tokens={max_tokens}，思考 {reasoning} 字，正文 {content} 字）"
    return TruncatedError(msg, by_length=True, reasoning_chars=reasoning, content_chars=content)


@dataclass
class ChatResult:
    text: str
    finish_reason: str | None
    reasoning_chars: int = 0
    max_tokens: int = 0


def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


class Progress:
    """单行进度显示：后台线程每 0.5 秒刷新一次。"""

    def __init__(self, label: str, stream=sys.stderr):
        self.label = label
        self.out = stream
        self.tty = hasattr(stream, "isatty") and stream.isatty()
        self.status = "连接中"
        self.content_chars = 0
        self.reasoning_chars = 0
        self.t0 = time.time()
        self._last_len = 0
        self._last_plain = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        if self.tty:
            self.out.write("\r" + " " * self._last_len + "\r")
            self.out.flush()

    def line(self) -> str:
        el = time.time() - self.t0
        s = f"{self.label} {self.status} | 已接收 {self.content_chars} 字"
        if self.reasoning_chars:
            s += f"（思考 {self.reasoning_chars} 字）"
        return s + f" | {el:.0f}s"

    def _run(self):
        while not self._stop.wait(0.5):
            text = self.line()
            if self.tty:
                w = _width(text)
                self.out.write("\r" + text + " " * max(0, self._last_len - w))
                self._last_len = w
                self.out.flush()
            elif time.time() - self._last_plain >= 15:
                self.out.write(text + "\n")
                self.out.flush()
                self._last_plain = time.time()


def _short(exc: BaseException | None) -> str:
    if exc is None:
        return ""
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, requests.Timeout):
        return "超时"
    if isinstance(exc, requests.ConnectionError):
        return "连接失败"
    return str(exc)[:60]


def _error_text(obj) -> str:
    """从响应体里的 error 字段取出可读信息。"""
    err = obj.get("error") if isinstance(obj, dict) else None
    if err is None:
        return ""
    if isinstance(err, dict):
        return " ".join(str(err.get(k, "")) for k in ("code", "type", "message") if err.get(k)).strip() or json.dumps(err, ensure_ascii=False)
    return str(err)


def _classify_body_error(obj) -> None:
    """HTTP 200 但响应体里是错误（中转站常见）：额度/鉴权类直接致命，其余当作临时错误重试。"""
    msg = _error_text(obj)
    if not msg:
        return
    low = msg.lower()
    code = obj["error"].get("code") if isinstance(obj.get("error"), dict) else None
    status = obj["error"].get("status") if isinstance(obj.get("error"), dict) else None
    if str(code) == "429" or str(status) == "429" or any(h in low for h in QUOTA_HINTS):
        raise FatalAPIError(f"额度用尽（响应体错误）：{msg[:200]}")
    if any(h in low for h in AUTH_HINTS):
        raise FatalAPIError(f"鉴权失败（响应体错误）：{msg[:200]}")
    raise RuntimeError(f"服务端返回错误：{msg[:200]}")


def _check_status(resp: requests.Response) -> None:
    if resp.status_code < 400:
        return
    body = ""
    try:
        body = _error_text(resp.json()) or resp.text[:200]
    except Exception:  # noqa: BLE001
        body = resp.text[:200] if resp.text else ""
    if resp.status_code in (400, 413, 422) and any(h in body.lower() for h in MAX_TOKENS_HINTS):
        raise MaxTokensTooLarge(f"HTTP {resp.status_code}：{body}", None)
    if resp.status_code in FATAL_STATUS:
        raise FatalAPIError(f"{FATAL_STATUS[resp.status_code]}，HTTP {resp.status_code}：{body}".rstrip("："))
    resp.raise_for_status()


def _read_stream(resp: requests.Response, progress: Progress | None, max_tokens: int) -> ChatResult:
    if progress:
        progress.status = "等待首字"
    parts: list[str] = []
    finish: str | None = None
    got_done = False
    reasoning = 0
    for raw in resp.iter_lines(decode_unicode=False):
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            got_done = True
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        _classify_body_error(chunk)
        choices = chunk.get("choices") or []
        if not choices:
            continue
        ch = choices[0]
        delta = ch.get("delta") or {}
        rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
        c = delta.get("content") or ""
        if rc:
            reasoning += len(rc)
        if progress:
            if rc:
                progress.reasoning_chars += len(rc)
                progress.status = "思考中"
            if c:
                progress.content_chars += len(c)
                progress.status = "接收中"
        if c:
            parts.append(c)
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
    content = sum(map(len, parts))
    if finish == "length":
        raise _length_error(reasoning, content, max_tokens)
    if not got_done and finish is None:
        raise TruncatedError(f"流式响应没有正常结束（连接被提前关闭；思考 {reasoning} 字，正文 {content} 字）",
                             reasoning_chars=reasoning, content_chars=content)
    return ChatResult("".join(parts), finish, reasoning, max_tokens)


def stream_chat(api_base: str, api_key: str, model: str, messages: list[dict], temperature: float,
                top_p: float, max_tokens: int, timeout: int, progress: Progress | None = None,
                retries: int = 5, stream: bool = True, backoff_cap: float = 60.0,
                max_tokens_cap: int = 32768, extra_body: dict | None = None) -> ChatResult:
    url = api_base.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {"model": model, "messages": messages, "temperature": temperature,
               "top_p": top_p, "max_tokens": max_tokens, "stream": stream}
    if extra_body:
        payload.update(extra_body)

    last_err: Exception | None = None
    attempt, downgrades = 0, 0
    while attempt < retries:
        attempt += 1
        if progress:
            progress.content_chars = progress.reasoning_chars = 0
            progress.status = "连接中" if attempt == 1 else f"第 {attempt}/{retries} 次尝试（上次：{_short(last_err)}）"
        try:
            with requests.post(url, headers=headers, json=payload, timeout=(30, timeout), stream=stream) as resp:
                _check_status(resp)
                ctype = resp.headers.get("Content-Type", "")
                if stream and "event-stream" in ctype:
                    return _read_stream(resp, progress, payload["max_tokens"])
                if progress:
                    progress.status = "等待完整响应"
                data = json.loads(resp.content.decode("utf-8"))
                _classify_body_error(data)
                ch = data["choices"][0]
                msg = ch.get("message") or {}
                content = msg.get("content") or ""
                reasoning = len(msg.get("reasoning_content") or msg.get("reasoning") or "")
                if ch.get("finish_reason") == "length":
                    raise _length_error(reasoning, len(content), payload["max_tokens"])
                return ChatResult(content, ch.get("finish_reason"), reasoning, payload["max_tokens"])
        except FatalAPIError:
            raise
        except MaxTokensTooLarge as exc:
            # max_tokens 超过模型/中转站允许的上限：降到解析出的上限（解析不到就减半）再试，不计入重试次数
            cur = payload["max_tokens"]
            limit = _parse_token_limit(str(exc), cur)
            new = limit if (limit and limit < cur) else cur // 2
            if new < 1024:
                raise FatalAPIError(f"max_tokens 已降到 {cur} 仍被拒绝：{exc}")
            payload["max_tokens"] = new
            max_tokens_cap = min(max_tokens_cap, new)
            last_err = exc
            attempt -= 1
            downgrades += 1
            if downgrades > 10:
                raise FatalAPIError(f"max_tokens 连续下调 10 次仍被拒绝：{exc}")
            if progress:
                progress.status = f"max_tokens={cur} 超过上限，降到 {new} 重试"
            continue
        except TruncatedError as exc:
            last_err = exc
            if attempt >= retries:
                break
            if exc.by_length:
                if payload["max_tokens"] >= max_tokens_cap:
                    break  # 已到上限，再试也是同样被截断
                payload["max_tokens"] = min(max_tokens_cap, payload["max_tokens"] * 2)
                if progress:
                    progress.status = f"被截断，max_tokens 提高到 {payload['max_tokens']} 重试"
                time.sleep(1)
            else:
                wait = min(backoff_cap, 2 ** attempt) * random.uniform(0.75, 1.25)
                if progress:
                    progress.status = f"流式中断，{wait:.0f}s 后重试"
                time.sleep(wait)
        except Exception as exc:  # noqa: BLE001  临时错误：重试
            last_err = exc
            if attempt < retries:
                wait = min(backoff_cap, 2 ** attempt) * random.uniform(0.75, 1.25)
                if progress:
                    progress.status = f"出错（{_short(exc)}），{wait:.0f}s 后重试"
                time.sleep(wait)
    if isinstance(last_err, TruncatedError):
        raise TruncatedError(f"{last_err}（已尝试 {attempt} 次）", by_length=last_err.by_length,
                             reasoning_chars=last_err.reasoning_chars, content_chars=last_err.content_chars)
    detail = _short(last_err) if isinstance(last_err, requests.RequestException) else str(last_err)
    raise RuntimeError(f"调用接口失败（已重试 {retries} 次）：{detail}")
