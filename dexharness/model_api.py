"""One request to the model: OpenAI's Responses API, streamed, on the ChatGPT plan's usage.

Reasoning comes back encrypted and is sent again as it came. ``store`` is off. The episode's id
goes in headers so that its requests reach the servers that hold its cache. The record keeps only
timing and request headers. Routing state stays in memory for the current turn."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from email.message import Message
from typing import Any

from signin import RESOURCE, SignIn, SignInError, open_direct

#: Model context window in tokens.
CONTEXT_WINDOW = 272_000
#: Seconds the stream may stay silent before the request is given up.
SILENT_S = 300
#: Response headers worth keeping. Nothing that names the account.
KEPT_HEADERS = ("x-oai-request-id", "x-request-id", "x-models-etag", "openai-processing-ms", "retry-after")


class ModelError(Exception):
    """A request that did not give an answer.

    ``kind``: ``limit`` (the plan's usage limit; ``lifts_at`` when known), ``overflow``
    (the context is too long), ``retry`` (busy, cut off or unreachable: the same request
    may work later; ``wait_s`` when the server said), ``signin`` (the sign-in was refused)
    or ``refused`` (the server will not take this request as it is)."""

    def __init__(
        self,
        kind: str,
        message: str,
        status: int | None = None,
        wait_s: float | None = None,
        lifts_at: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind, self.status, self.wait_s, self.lifts_at = kind, status, wait_s, lifts_at

    def __str__(self) -> str:
        where = f" ({self.status})" if self.status else ""
        word = "usage limit" if self.kind == "limit" else self.kind
        return f"{word}{where}: {self.args[0]}"


@dataclass
class Reply:
    output: list[dict[str, Any]]
    usage: dict[str, Any]
    status: str
    response_id: str | None = None
    turn_state: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    first_s: float | None = None
    total_s: float = 0.0
    model: str | None = None
    incomplete: dict[str, Any] | None = None
    events: dict[str, int] = field(default_factory=dict)


def _kept(headers: Message) -> dict[str, str]:
    out = {}
    for key, value in headers.items():
        k = key.lower()
        if k in KEPT_HEADERS:
            out[k] = value[:200]
    return out


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def classify(status: int | None, error: dict[str, Any], headers: dict[str, str]) -> ModelError:
    """What a refusal means for the run."""
    code = str(error.get("code") or error.get("type") or "")
    said = f"{code} {error.get('message', '')}".lower()
    # Keep the classification for retry decisions without archiving the provider's message.
    message = "model request failed"
    wait = _number(headers.get("retry-after"))
    if "context_length" in said or "context window" in said or "too many tokens" in said:
        return ModelError("overflow", message, status)
    if "usage_limit" in said or "usage limit" in said or "insufficient_quota" in said:
        lifts = _number(error.get("resets_at"))
        if lifts is None and (inn := _number(error.get("resets_in_seconds"))) is not None:
            lifts = time.time() + inn
        if lifts is None and wait is not None:
            lifts = time.time() + wait
        return ModelError("limit", message, status, lifts_at=lifts)
    if status == 401:
        return ModelError("signin", message, status)
    passing = any(w in said for w in ("server_error", "rate_limit", "overloaded", "temporar"))
    if status is None or status in (408, 409, 429) or status >= 500 or passing:
        return ModelError("retry", message, status, wait_s=wait)
    return ModelError("refused", message, status)


def _signed[T](get: Callable[[], T]) -> T:
    """A step of the sign-in, its failures as the model's."""
    try:
        return get()
    except SignInError as exc:
        raise ModelError("signin", str(exc)) from None
    except OSError as exc:
        raise ModelError("retry", f"the sign-in could not be renewed: {exc}") from None


def tools_item(tools: list[dict[str, Any]]) -> dict[str, Any]:
    """The tools as one input item (role developer, the namespace "functions")."""
    return {"type": "additional_tools", "role": "developer",
            "tools": [{"type": "namespace", "name": "functions", "description": "", "tools": tools}]}


class Model:
    def __init__(self, signin: SignIn, model: str, effort: str, session_id: str, summary: str = "detailed") -> None:
        self.signin, self.model, self.effort, self.session_id = signin, model, effort, session_id
        self.summary = summary

    def body(
        self, instructions: str, items: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        # Place tool definitions and the developer message before the conversation on every request.
        return {
            "model": self.model,
            "input": [tools_item(tools),
                      {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": instructions}]}, *items],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "reasoning": {"effort": self.effort, "summary": self.summary, "context": "all_turns"},
            "store": False,
            "stream": True,
            "include": ["reasoning.encrypted_content"],
            "text": {"verbosity": "low"},
            "prompt_cache_key": self.session_id,
        }

    def headers(self, turn_state: str | None) -> dict[str, str]:
        """What goes with the body, but the token."""
        out = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "session-id": self.session_id,
            "thread-id": self.session_id,
            "x-client-request-id": self.session_id,
        }
        if turn_state:  # sticky routing, within one turn only
            out["x-codex-turn-state"] = turn_state
        return out

    def send(self, body: dict[str, Any], turn_state: str | None = None) -> Reply:
        """The whole answer, or a ModelError. A token the server refuses is renewed once."""
        data = json.dumps(body).encode()
        token = _signed(self.signin.token)
        try:
            return self._send(data, token, turn_state)
        except ModelError as exc:
            if exc.kind != "signin":
                raise
        _signed(lambda: self.signin.renew(rejected=token))
        return self._send(data, _signed(self.signin.token), turn_state)

    def _open(self, data: bytes, headers: dict[str, str]) -> Any:
        req = urllib.request.Request(f"{RESOURCE}/responses", data=data, headers=headers)
        try:
            return open_direct(req, timeout=SILENT_S)
        except urllib.error.HTTPError as e:
            with e:
                raw = e.read(65536).decode("utf-8", "replace")
            try:
                error = json.loads(raw).get("error") or {}
                if not isinstance(error, dict):
                    error = {"message": str(error)}
            except (ValueError, AttributeError):
                error = {"message": raw[:600]}
            raise classify(e.code, error, _kept(e.headers)) from None
        except (OSError, ValueError):
            raise ModelError("retry", "the model server cannot be reached") from None

    def _send(self, data: bytes, token: str, turn_state: str | None) -> Reply:
        t0 = time.monotonic()
        resp = self._open(data, {**self.headers(turn_state), "Authorization": f"Bearer {token}"})
        with resp:
            return self._read(resp, t0)

    def _read(self, resp: Any, t0: float) -> Reply:
        kept = _kept(resp.headers)
        reply = Reply([], {}, "", turn_state=resp.headers.get("x-codex-turn-state"), headers=kept)
        items: dict[int, dict[str, Any]] = {}
        final: dict[str, Any] | None = None
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                event = json.loads(payload)
                kind = str(event.get("type", "?"))
                reply.events[kind] = reply.events.get(kind, 0) + 1
                if reply.first_s is None:
                    reply.first_s = round(time.monotonic() - t0, 3)
                if kind == "response.output_item.done":
                    items[int(event.get("output_index", len(items)))] = event["item"]
                elif kind in ("response.completed", "response.incomplete", "response.failed"):
                    final = event.get("response") or {}
                elif kind == "error":
                    raise classify(None, event.get("error") or event, kept)
        except (OSError, ValueError) as e:  # cut off, or a line that is not JSON
            raise ModelError("retry", f"the answer was cut off: {e}") from None
        reply.total_s = round(time.monotonic() - t0, 3)
        if final is None:
            raise ModelError("retry", "the answer ended before it was complete")
        if final.get("status") == "failed" or final.get("error"):
            raise classify(None, final.get("error") or {"message": "failed"}, kept)
        reply.output = [items[k] for k in sorted(items)] or list(final.get("output") or [])
        reply.usage = final.get("usage") or {}
        reply.status = str(final.get("status") or "completed")
        reply.response_id = final.get("id")
        reply.model = final.get("model")
        reply.incomplete = final.get("incomplete_details")
        return reply
