# SPDX-FileCopyrightText: Copyright 2026 KRAFTON AI
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Some tool-call checks and messages are adapted from NVlabs/RoboLab
# policies/ai_native/agentic/app_server.py. See LICENSE-RoboLab.

"""One conversation per episode.

Every request starts with tool definitions and the developer message. Observations
include text and the camera images. The model can call tools before issuing an action.
A compacted conversation contains the task, summary, each successfully read skill
with its original call and result, and the newest observations. The archive keeps all observations.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from archive import MAX_MEMORY_CALLS_PER_TURN, MemoryToolError
from model_api import CONTEXT_WINDOW, Model, ModelError, Reply, tools_item

# ---------------------------------------------------------------- what the model reads
OBSERVATION_LINE = ("Current persistent observation_id={n}. Older observations can be recalled with the memory_* tools. Memory lookup "
                    "does not count as the one robot policy action.")
CAPTURED = ("Policy output captured for host validation. It has not been executed yet. End the turn without another policy-output "
            "call.")
REJECTED = "Tool input rejected; nothing was executed: {why}"

#: Compact when the conversation reaches this fraction of the context window.
COMPACT_AT = 0.9
#: Token budget for recent observations, measured by retain_cost.
RETAIN_TOKENS = 64_340
#: Marker where a text was cut in the middle.
TRUNCATED = "…{n} tokens truncated…"
#: Summary request during compaction.
SUMMARY_PROMPT = ("Your context is almost full. The conversation so far will be taken out of it and replaced by the task, what you "
                  "write now and the newest observations. "
                  "Summary only. Record the target, constraints, last observed decision and time left. "
                  "For each hand, record its current role, support, unfinished motion, early stops and "
                  "the evidence for any suspected slip. Preserve task progress, remaining items, "
                  "protected objects and any moving target. Label locations with frame and observation. "
                  "Distinguish observed outcomes from estimates, rejected proposals and actions awaiting "
                  "host validation. Include the last failed approach and the next useful check. "
                  "If the current action was already captured, say so explicitly.")
#: Prefixes for the task and summary after compaction.
TASK_LEAD = "The task of this episode, from its first observation:\n\n"
SUMMARY_LEAD = "Your summary of the episode so far (the conversation before it was taken out):\n\n"

# ---------------------------------------------------------------- limits
#: A tool result's text longer than this is cut in the middle (about 10,000 tokens).
TRUNCATE_CHARS = 40_000
#: Tokens a picture is taken to cost before the server has counted it.
IMAGE_TOKENS = 700
#: Seconds before a request that failed for a passing reason is sent again.
RETRY_S = (2, 10, 30, 60)
#: Maximum requests in one turn.
MAX_REQUESTS_PER_TURN = 64
NO_SUMMARY = "(There is no summary: the context was too long to write one.)"


class SessionError(RuntimeError):
    """The turn cannot give a policy output."""


def function_tool(spec: dict[str, Any]) -> dict[str, Any]:
    """A tool as the harness defines it (``inputSchema``) as the model is sent it: a function tool, `strict` false, the schema
    whole (every word, in the harness's order), each ``properties`` sorted by name."""
    def schema(x: Any) -> Any:
        if isinstance(x, list):
            return [schema(v) for v in x]
        if not isinstance(x, dict):
            return x
        return {k: ({n: schema(v[n]) for n in sorted(v)} if k == "properties" else schema(v)) for k, v in x.items()}
    return {"type": "function", "name": spec["name"], "description": spec["description"], "strict": False,
            "parameters": schema(spec["inputSchema"])}


def _text(text: str) -> dict[str, Any]:
    return {"type": "input_text", "text": text}


def _user(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {"type": "message", "role": "user", "content": parts}


def _task(parts: list[dict[str, Any]]) -> str:
    """The episode's task as its first observation gives it: the "task" of its text (JSON), else that whole text."""
    text = next((str(p.get("text", "")) for p in parts if p.get("type") == "input_text"), "")
    try:
        task = json.loads(text).get("task")
    except (ValueError, AttributeError):
        task = None
    return task if isinstance(task, str) and task.strip() else text


def _is_observation(item: dict[str, Any]) -> bool:
    """An observation message: a user message that ends with the observation_id line (a cut one keeps that line)."""
    parts = item.get("content") if item.get("type") == "message" and item.get("role") == "user" else None
    return bool(parts) and isinstance(parts[-1], dict) and str(parts[-1].get("text", "")).startswith(OBSERVATION_LINE.split("{")[0])


def _middle(text: str, keep: int) -> str:
    """The text cut in the middle to about ``keep`` characters, with a marker where it was cut."""
    if len(text) <= keep:
        return text
    half = max(0, keep // 2)
    return f"{text[:half]}{TRUNCATED.format(n=max(1, round((len(text) - 2 * half) / 4)))}{text[len(text) - half:]}"


def _cut(text: str) -> str:
    return _middle(text, TRUNCATE_CHARS)


def tool_output(content: list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """A tool's result as the model is sent it: one text alone as a string, otherwise the list (texts and pictures)."""
    content = [{**c, "text": _cut(c["text"])} if c.get("type") == "input_text" else c for c in content]
    if len(content) == 1 and content[0].get("type") == "input_text":
        return content[0]["text"]
    return content


def _images(item: dict[str, Any]) -> list[dict[str, Any]]:
    parts = item.get("output") if item.get("type") == "function_call_output" else item.get("content")
    return [p for p in parts if isinstance(p, dict) and p.get("type") == "input_image"] if isinstance(parts, list) else []


def estimate(item: dict[str, Any]) -> int:
    """Tokens an item adds, before the server has counted it."""
    text = len(json.dumps({k: v for k, v in item.items() if k not in ("output", "content", "encrypted_content")}))
    for key in ("output", "content"):
        v = item.get(key)
        if isinstance(v, str):
            text += len(v)
        elif isinstance(v, list):
            text += sum(len(str(p.get("text", ""))) for p in v if isinstance(p, dict))
    return IMAGE_TOKENS * len(_images(item)) + text // 3 + len(item.get("encrypted_content") or "") // 8


def retain_cost(part: dict[str, Any]) -> float:
    """A part of an observation in the count RETAIN_TOKENS is in: a text, its characters / 4; a picture, its 32-pixel squares + 4."""
    if part.get("type") == "input_text":
        return len(str(part.get("text", ""))) / 4
    url = part.get("image_url")
    if part.get("type") != "input_image" or not isinstance(url, str) or not url.startswith("data:"):
        return 0
    from PIL import Image  # only here: the rest of the loop needs no picture library
    w, h = Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2]))).size
    return math.ceil(w / 32) * math.ceil(h / 32) + 4


def _units(parts: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """An observation's parts in the pieces a cut keeps or leaves out whole: a camera's name, picture tag, picture and closing
    tag together; any other text alone."""
    out, i = [], len(parts) - 1
    while i >= 0:
        is_text = lambda k, f: 0 <= k and parts[k].get("type") == "input_text" and f(str(parts[k].get("text", "")))
        if (is_text(i, lambda t: t == "</image>") and i >= 1 and parts[i - 1].get("type") == "input_image"
                and is_text(i - 2, lambda t: t.startswith("<image"))):
            start = i - 3 if is_text(i - 3, lambda t: t.startswith("Camera: ")) else i - 2
            out.append(parts[start:i + 1]); i = start - 1
        else:
            out.append([parts[i]]); i -= 1
    return out[::-1]


def retain(users: list[tuple[int, dict[str, Any]]], budget: float = RETAIN_TOKENS) -> list[tuple[int | None, dict[str, Any]]]:
    """The newest observations a compaction keeps, oldest first: whole ones from the newest
    back while they fit; of the first one that does not fit, its last pieces that do, the first of them, if a text, cut in the
    middle to fill what is left. A cut observation is a new item (no number)."""
    kept: list[tuple[int | None, dict[str, Any]]] = []
    room = budget
    for n, item in reversed(users):
        parts = list(item.get("content") or [])
        cost = sum(retain_cost(p) for p in parts)
        if cost <= room:
            kept.append((n, item)); room -= cost
            continue
        tail: list[dict[str, Any]] = []
        for unit in reversed(_units(parts)):
            c = sum(retain_cost(p) for p in unit)
            if c <= room:
                tail[:0] = unit; room -= c
                continue
            if len(unit) == 1 and unit[0].get("type") == "input_text" and room * 4 > len(TRUNCATED) + 8:
                tail.insert(0, _text(_middle(str(unit[0]["text"]), int(room * 4) - len(TRUNCATED))))
            break
        if tail:
            kept.append((None, _user(tail)))
        break
    return kept[::-1]


def _ranges(numbers: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for n in numbers:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return out


def _sha(value: Any) -> str:
    return hashlib.sha256((value if isinstance(value, str) else json.dumps(value, sort_keys=True)).encode()).hexdigest()[:12]


def counted(usage: dict[str, Any]) -> dict[str, int]:
    """The server's usage of one request in the names the record uses."""
    i, o = int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)
    return {"cacheWriteInputTokens": 0, "cachedInputTokens": int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0),
            "inputTokens": i, "outputTokens": o, "reasoningOutputTokens": int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0),
            "totalTokens": int(usage.get("total_tokens") or i + o)}


class Record:
    """The episode's record beside the archive:
    session.jsonl   every item the model was given or gave, numbered: session_meta, the tools shown, turn_context, response_item,
                    compacted, token_usage_record. Pictures are files in img/, named by their content's hash.
    requests.jsonl  every request: which items it sent (by number), its other fields and headers (never the token), and the
                    answer (status, timing, usage, the server's headers, the items it gave). request.py rebuilds a request."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.img = folder, folder / "img"
        self.img.mkdir(parents=True, exist_ok=True)

    def _append(self, name: str, row: dict[str, Any]) -> None:
        with open(self.folder / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    def line(self, kind: str, payload: Any, **more: Any) -> None:
        self._append("session.jsonl", {"timestamp": time.time(), "type": kind, **more, "payload": self.store(payload)})

    def request(self, row: dict[str, Any]) -> None:
        self._append("requests.jsonl", row)

    def store(self, value: Any) -> Any:
        """An item as it is written down: each picture a file, named by its hash."""
        if isinstance(value, list):
            return [self.store(v) for v in value]
        if not isinstance(value, dict):
            return value
        url = value.get("image_url")
        if value.get("type") == "input_image" and isinstance(url, str) and url.startswith("data:"):
            head, _, data = url.partition(",")
            raw = base64.b64decode(data)
            name = f"{hashlib.sha256(raw).hexdigest()[:20]}.{'png' if 'png' in head else 'jpg'}"
            if not (self.img / name).is_file():
                (self.img / name).write_bytes(raw)
            return {**{k: v for k, v in value.items() if k != "image_url"}, "image_file": f"img/{name}", "image_mime": head[5:].split(";")[0]}
        return {k: self.store(v) for k, v in value.items()}


@dataclass
class TurnResult:
    tool_call: dict[str, Any] | None
    observation_id: int
    turn_id: str
    text: str = ""
    reasoning_summary: list[str] = field(default_factory=list)
    assistant_text: list[str] = field(default_factory=list)
    item_types: list[str] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    memory_calls: int = 0
    requests: int = 0
    compacted: int = 0
    timing: dict[str, Any] = field(default_factory=dict)


class Session:
    """One conversation per episode. ``memory`` is the archive (its ``call`` runs the memory tools and the calculators);
    ``tools`` are every tool in the harness's form, those named in ``output_names`` being the policy-output tools."""

    def __init__(self, *, memory: Any, instructions: str, tools: list[dict[str, Any]], output_names: set[str], model: Model,
                 record: Record, window: int = CONTEXT_WINDOW,
                 compact_at: float = COMPACT_AT) -> None:
        names = [t["name"] for t in tools]
        assert len(set(names)) == len(names) and output_names <= set(names), "tool names must be unique and include the outputs"
        self.memory, self.model, self.rec = memory, model, record
        self.thread = model.session_id
        self.developer = instructions.strip()
        self.given = [dict(t) for t in tools]
        self.tools = [function_tool(t) for t in tools]
        self.output_names = frozenset(output_names)
        self.window, self.limit = window, int(window * compact_at)
        self.context: list[tuple[int, dict[str, Any]]] = []
        # One original call/result pair per skill, in order of first successful read this episode.
        self.skill_pairs: dict[str, tuple[tuple[int, dict[str, Any]], ...]] = {}
        self.n = self.requests = self.turns = self.compactions = 0
        self.base_tokens, self.added = 0, []
        self.compacted_at = -1  # the item count at the last compaction: one compaction until something is added
        self.task: str | None = None  # from the first observation; the new context after a compaction begins with it
        self.turn_state: str | None = None
        self.total = counted({}); self.last = counted({})
        self.rec.line("session_meta", {"id": self.thread, "timestamp": time.time(), "base_instructions": {"text": self.developer},
                                       "dynamic_tools": self.given, "model": model.model, "effort": model.effort,
                                       "reasoning_summary": model.summary, "context_window": window, "compact_at_tokens": self.limit,
                                       "transport": "dex-harness: OpenAI Responses API, Sign in with ChatGPT"})
        # Every request begins with the tools item, then the developer text. model_api.Model.body puts both in front of the
        # conversation. They are not kept in `context`, so they have no item number.
        self.rec.line("response_item", tools_item(self.tools), not_input=True)
        self.rec.line("response_item", {"type": "message", "role": "developer", "content": [_text(self.developer)]}, not_input=True)

    # ------------------------------------------------------------------ context
    def _add(self, item: dict[str, Any], side: bool = False) -> int:
        self.n += 1
        self.rec.line("response_item", item, n=self.n, **({"side": True} if side else {}))
        if not side:
            self.context.append((self.n, item))
            self.added.append(estimate(item))
        return self.n

    def tokens(self) -> int:
        """How full the context is: as the server last counted it, plus estimates since."""
        return self.base_tokens + sum(self.added)

    # ------------------------------------------------------------------ a turn
    def query(self, blocks: list[dict[str, Any]]) -> TurnResult:
        started = time.monotonic()
        observation_id, parts = self.memory.record_prompt(blocks)
        if self.task is None:
            self.task = _task(parts)
        parts.append(_text(OBSERVATION_LINE.format(n=observation_id)))
        self.turns += 1
        turn_id = str(uuid.uuid4())
        out = TurnResult(None, observation_id, turn_id)
        self.rec.line("turn_context", {"turn_id": turn_id, "model": self.model.model, "effort": self.model.effort,
                                       "summary": self.model.summary, "observation_id": observation_id})
        compactions = self.compactions
        self.turn_state = None  # sticky routing holds within one turn only
        self._add(_user(parts))
        memory_calls = 0
        first_output_s = None
        while True:
            if out.requests >= MAX_REQUESTS_PER_TURN:
                raise SessionError(f"{out.requests} requests in one turn without its end")
            if self.tokens() >= self.limit and self.n != self.compacted_at:  # before any request
                self._compact("the context is almost full")
            reply = self._send(turn_id)
            out.requests += 1
            for item in reply.output:
                kind = item.get("type")
                out.item_types.append(kind)
                if kind == "reasoning":
                    out.reasoning_summary += [s.get("text", "") for s in item.get("summary") or [] if isinstance(s, dict)]
                elif kind == "message":
                    out.assistant_text.append("".join(str(p.get("text", "")) for p in item.get("content") or [] if isinstance(p, dict)))
            calls = [i for i in reply.output if i.get("type") == "function_call"]
            if not calls:
                break
            asked_again = out.tool_call is not None  # the action was captured in an earlier answer
            for call in calls:
                name, raw = call.get("name"), call.get("arguments")
                arguments: Any = raw
                try:
                    if not isinstance(name, str) or not name:
                        raise MemoryToolError("tool name is missing")
                    try:
                        arguments = json.loads(raw) if isinstance(raw, str) else raw
                    except json.JSONDecodeError as exc:
                        raise MemoryToolError(f"tool arguments are malformed JSON: {exc}") from exc
                    if not isinstance(arguments, dict):
                        raise MemoryToolError("tool arguments must be a JSON object")
                    if name in self.output_names:
                        if out.tool_call is not None:
                            raise MemoryToolError("a policy-output tool was already accepted")
                        out.tool_call = {"name": name, "arguments": arguments}
                        first_output_s = first_output_s or time.monotonic() - started
                        content, summary = [_text(CAPTURED)], "captured_not_executed"
                    elif name in {t["name"] for t in self.given}:
                        if out.tool_call is not None:
                            raise MemoryToolError("memory cannot be queried after the policy output")
                        memory_calls += 1
                        if memory_calls > MAX_MEMORY_CALLS_PER_TURN:
                            raise MemoryToolError("memory-tool call limit reached for this turn")
                        content = self.memory.call(name, arguments)
                        summary = {"content_items": len(content)}
                    else:
                        raise MemoryToolError("unknown or disabled tool")
                    success = True
                except MemoryToolError as exc:
                    success, summary, content = False, str(exc), [_text(REJECTED.format(why=exc))]
                self.memory.record_call(tool=str(name), arguments=arguments, success=success, result=summary)
                out.calls.append({"tool": name, "arguments": arguments, "call_id": call.get("call_id"), "success": success,
                                  "content": content})
                skill = success and name == "read_skill"
                output = content[0]["text"] if skill else tool_output(content)
                self._add({"type": "function_call_output", "call_id": call.get("call_id"), "output": output})
                if skill and arguments["name"] not in self.skill_pairs:
                    # A reply can contain several calls. Pair this result with its actual call.
                    original = next(entry for entry in reversed(self.context) if entry[1] is call)
                    self.skill_pairs[arguments["name"]] = (original, self.context[-1])
            given = {t["name"] for t in self.given}
            if asked_again and any(c["tool"] in given and not c["success"] for c in out.calls[-len(calls):]):
                break  # a tool call after the captured action is refused and ends the turn
        out.memory_calls, out.compacted = memory_calls, self.compactions - compactions
        out.text = "".join(out.assistant_text)
        out.timing = {"time_to_policy_output_s": first_output_s, "turn_total_s": time.monotonic() - started, "requests": out.requests}
        self.memory.record_event("turn_completed", {"turn_id": turn_id, "observation_id": observation_id, "memory_calls": memory_calls,
                                                    "output_tool": out.tool_call["name"] if out.tool_call else None, "timing": out.timing})
        if out.tool_call is None:
            raise SessionError("the model completed the turn without a policy-output tool")
        return out

    # ------------------------------------------------------------------ requests
    def _send(self, turn_id: str) -> Reply:
        tries, compacted = 0, False
        while True:
            try:
                return self._request("turn", turn_id)
            except ModelError as exc:
                if exc.kind == "overflow" and not compacted:
                    self._compact(f"the server said the context is too long: {exc}")
                    compacted = True
                    continue
                if exc.kind == "retry" and tries < len(RETRY_S):
                    wait = max(RETRY_S[tries], min(exc.wait_s or 0, 300))
                    tries += 1
                    print(f"  model: {exc}; again in {wait:.0f} s", flush=True)
                    time.sleep(wait)
                    continue
                raise

    def _request(self, purpose: str, turn_id: str | None, sent: list[tuple[int, dict[str, Any]]] | None = None,
                 more: list[tuple[int, dict[str, Any]]] = (), **extra: Any) -> Reply:
        whole = sent is None
        sent = self.context if sent is None else sent
        items = [i for _, i in sent] + [i for _, i in more]
        body = self.model.body(self.developer, items, self.tools) | extra
        self.requests += 1
        row: dict[str, Any] = {"n": self.requests, "at": time.time(), "purpose": purpose, "turn_id": turn_id, "thread": self.thread,
                               "context": _ranges([n for n, _ in sent]), "more": [n for n, _ in more],
                               "instructions": _sha(self.developer), "tools": _sha(self.tools),
                               "fields": {k: v for k, v in body.items() if k not in ("instructions", "input", "tools")},
                               "headers": {k: "(sent)" if k == "x-codex-turn-state" else v for k, v in self.model.headers(self.turn_state).items()},
                               "estimated_tokens": self.tokens() if whole else sum(estimate(i) for i in items)}
        try:
            reply = self.model.send(body, self.turn_state)
        except ModelError as exc:
            row["error"] = {"kind": exc.kind, "status": exc.status, "message": str(exc), "wait_s": exc.wait_s, "lifts_at": exc.lifts_at}
            self.rec.request(row)
            raise
        if self.turn_state is None:
            self.turn_state = reply.turn_state
        side = purpose != "turn" or all(i.get("type") == "reasoning" for i in reply.output)  # reasoning alone is never sent back
        numbers = [self._add(i, side=side) for i in reply.output]
        use = counted(reply.usage)
        self.last = use
        self.total = {k: self.total[k] + use[k] for k in use}
        self.rec.line("token_usage_record", {"usage": use, "request": self.requests})
        row["reply"] = {"response_id": reply.response_id, "model": reply.model, "status": reply.status, "incomplete": reply.incomplete,
                        "first_s": reply.first_s, "total_s": reply.total_s, "usage": reply.usage, "headers": reply.headers,
                        "events": reply.events, "output": numbers, "turn_state_given": bool(reply.turn_state)}
        self.rec.request(row)
        if purpose == "turn":  # the server's count covers the context sent and the items it gave; later items are estimated
            self.base_tokens, self.added = use["inputTokens"] + use["outputTokens"], []
        return reply

    def usage(self) -> dict[str, Any]:
        """The episode's usage: the last request and the total."""
        return {"last": dict(self.last), "modelContextWindow": self.window, "total": dict(self.total)}

    # ------------------------------------------------------------------ compaction
    def _skill_items(self) -> list[tuple[int, dict[str, Any]]]:
        return [entry for pair in self.skill_pairs.values() for entry in pair]

    def _fit(self, tokens: int) -> list[tuple[int, dict[str, Any]]]:
        """Keep the skill pairs and the newest items that fit in a shorter summary request."""
        if sum(estimate(i) for _, i in self.context) <= tokens:
            return list(self.context)
        skills = self._skill_items()
        pinned = {n for n, _ in skills}
        tokens -= sum(estimate(i) for _, i in skills)
        part = [(n, i) for n, i in self.context if n not in pinned]
        sizes = [estimate(i) for _, i in part]
        while part and (sum(sizes) > tokens or part[0][1].get("type") == "function_call_output"):
            part.pop(0); sizes.pop(0)
        return [*skills, *part]

    def _summary(self) -> str:
        """The model writes a summary, asked with SUMMARY_PROMPT, no tool allowed: on the whole context, or where that is too
        long, on its newest end that fits in half the limit."""
        asked = self._add(_user([_text(SUMMARY_PROMPT)]), side=True)
        prompt = (asked, _user([_text(SUMMARY_PROMPT)]))
        tries = [self.context]
        end = self._fit(self.limit // 2)
        if len(end) < len(self.context):
            tries.append(end)
        for part in tries:
            try:
                reply = self._request("summary", None, sent=part, more=[prompt], tool_choice="none")
            except ModelError as exc:
                if exc.kind != "overflow":
                    raise
                continue
            said = "\n".join("".join(str(p.get("text", "")) for p in i.get("content") or [] if isinstance(p, dict))
                             for i in reply.output if i.get("type") == "message").strip()
            return said or NO_SUMMARY
        return NO_SUMMARY

    def _again(self, ask: Callable[[], Any]) -> Any:
        """A compaction's request, sent again after a passing error as a turn's request is."""
        tries = 0
        while True:
            try:
                return ask()
            except ModelError as exc:
                if exc.kind != "retry" or tries >= len(RETRY_S):
                    raise
                wait = max(RETRY_S[tries], min(exc.wait_s or 0, 300))
                tries += 1
                print(f"  model: {exc}; again in {wait:.0f} s", flush=True)
                time.sleep(wait)

    def _compact(self, why: str) -> None:
        """Rebuild the context with the task, summary, all distinct skills read so far,
        and retained observations in chronological order. Each request still begins
        with the tools and developer text."""
        before = self.tokens()
        print(f"  compacting: {why} (about {before} tokens)", flush=True)
        observations = [(n, i) for n, i in self.context if _is_observation(i)]
        message = self._again(self._summary)
        kept = retain(observations)
        items_before = _ranges([n for n, _ in self.context])
        self.context, self.base_tokens, self.added = [], 0, []

        def put(n: int | None, item: dict[str, Any]) -> None:
            if n is None:
                self._add(item)
            else:
                self.context.append((n, item)); self.added.append(estimate(item))
        put(None, _user([_text(TASK_LEAD + (self.task or ""))]))
        put(None, _user([_text(SUMMARY_LEAD + message)]))
        for n, i in self._skill_items():
            put(n, i)
        for n, i in kept:
            put(n, i)
        self.compactions += 1
        self.compacted_at = self.n
        self.rec.line("compacted", {"message": message, "replacement_history": [i for _, i in self.context], "why": why,
                                    "tokens_before": before, "items_before": items_before,
                                    "items_after": _ranges([n for n, _ in self.context])})
