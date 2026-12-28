# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Modified by the DexHarness authors. Adapted from NVlabs/RoboLab
# policies/ai_native/agentic/app_server.py,
# keeping only the episode archive and its memory tools. Paths sent to the model are relative.
# record_prompt and call return Responses API content. See LICENSE-RoboLab.

"""The durable observation archive of one episode and its memory_* tools (RoboLab's, see above)."""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_RECALL_IMAGES = 12
MAX_MEMORY_CALLS_PER_TURN = 16
MAX_NOTES_BYTES = 64 * 1024

MEMORY_LIST_TOOL = "memory_list_observations"
MEMORY_GET_TOOL = "memory_get_observation"
MEMORY_HISTORY_TOOL = "memory_read_history"
MEMORY_READ_NOTES_TOOL = "memory_read_notes"
MEMORY_WRITE_NOTES_TOOL = "memory_write_notes"


class MemoryToolError(ValueError):
    pass


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(value), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_jsonable(value), allow_nan=False, separators=(",", ":")) + "\n")


def _safe_component(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return result or "agent"


def memory_tool_specs() -> list[dict[str, Any]]:
    """Return bounded dynamic tools for the host-managed observation archive."""

    return [
        {
            "type": "function",
            "name": MEMORY_LIST_TOOL,
            "description": "List saved observations from this RoboLab episode without loading image bodies.",
            "inputSchema": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100}},
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": MEMORY_GET_TOOL,
            "description": (
                "Load one saved observation and selected images. Omit image_indices only when the observation "
                f"has at most {MAX_RECALL_IMAGES} images."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "observation_id": {"type": "integer", "minimum": 0},
                    "image_indices": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "maxItems": MAX_RECALL_IMAGES,
                        "uniqueItems": True,
                    },
                },
                "required": ["observation_id"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": MEMORY_HISTORY_TOOL,
            "description": "Read recent observation, policy-call, validation, and host-execution events.",
            "inputSchema": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100}},
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": MEMORY_READ_NOTES_TOOL,
            "description": "Read the agent's durable notes for this episode.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "type": "function",
            "name": MEMORY_WRITE_NOTES_TOOL,
            "description": "Replace the agent's durable notes for this episode.",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string", "maxLength": MAX_NOTES_BYTES}},
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    ]


class EpisodeMemory:
    """Durable observation/tool archive for one policy, episode, and environment."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        policy: str,
        episode_idx: int,
        env_id: int,
        root_source: str = "explicit",
    ) -> None:
        if type(episode_idx) is not int or episode_idx < 0:
            raise ValueError("episode_idx must be a nonnegative integer")
        if type(env_id) is not int or env_id < 0:
            raise ValueError("env_id must be a nonnegative integer")
        base = (
            Path(root).expanduser().resolve()
            / _safe_component(policy)
            / f"episode_{episode_idx:06d}"
            / f"env_{env_id:03d}"
        )
        base.mkdir(parents=True, exist_ok=True)
        attempt = 0
        while (base / f"attempt_{attempt:03d}").exists():
            attempt += 1
        self.path = base / f"attempt_{attempt:03d}"
        self.path.mkdir(parents=False)
        self.observations_path = self.path / "observations"
        self.calls_path = self.path / "calls"
        self.observations_path.mkdir()
        self.calls_path.mkdir()
        self.notes_path = self.path / "NOTES.md"
        self.notes_path.write_text("# Agent episode notes\n", encoding="utf-8")
        self._observations: list[dict[str, Any]] = []
        self._call_index = 0
        _write_json(
            self.path / "memory_manifest.json",
            {
                "schema": "robolab.codex.agent-memory.v1",
                "policy": policy,
                "episode": episode_idx,
                "env_id": env_id,
                "attempt": attempt,
                "memory_root": str(Path(root).expanduser().resolve()),
                "memory_root_source": root_source,
                "created_unix_s": time.time(),
                "observation_semantics": "exact multimodal inputs sent at inference boundaries",
            },
        )

    def record_prompt(self, blocks: Sequence[Mapping[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
        """Persist exact prompt blocks and return the model's input content."""

        observation_id = len(self._observations)
        directory = self.observations_path / f"{observation_id:06d}"
        directory.mkdir()
        app_inputs: list[dict[str, Any]] = []
        text_items: list[str] = []
        images: list[dict[str, Any]] = []
        last_label = ""
        for block in blocks:
            if not isinstance(block, Mapping):
                raise ValueError("prompt blocks must be objects")
            kind = block.get("type")
            if kind == "text" and isinstance(block.get("text"), str):
                text_value = block["text"]
                text_items.append(text_value)
                last_label = text_value[-500:]
                app_inputs.append({"type": "input_text", "text": text_value})
                continue
            if kind != "image" or block.get("mimeType") not in {"image/jpeg", "image/png"}:
                raise ValueError("agent prompts support text and JPEG/PNG image blocks")
            data = block.get("data")
            if not isinstance(data, str):
                raise ValueError("image block data must be base64 text")
            if len(data) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
                raise ValueError("image block size is invalid")
            try:
                payload = base64.b64decode(data, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError("image block contains invalid base64") from exc
            if not payload or len(payload) > MAX_IMAGE_BYTES:
                raise ValueError("image block size is invalid")
            suffix = ".jpg" if block["mimeType"] == "image/jpeg" else ".png"
            image_path = directory / f"image_{len(images):03d}{suffix}"
            image_path.write_bytes(payload)
            descriptor = {
                "index": len(images),
                "mime_type": block["mimeType"],
                "path": str(image_path.relative_to(self.path)),
                "label": last_label,
                "bytes": len(payload),
            }
            images.append(descriptor)
            # Keep the image tag, but never expose the host or task directory to the model.
            app_inputs += [
                {"type": "input_text", "text": f'<image name=[Image #{len(images)}] path="{descriptor["path"]}">'},  # counted from 1, after the append
                {"type": "input_image", "image_url": f"data:{block['mimeType']};base64,{data}", "detail": "original"},
                {"type": "input_text", "text": "</image>"},
            ]
        if not app_inputs:
            raise ValueError("agent prompt must not be empty")
        record = {
            "observation_id": observation_id,
            "created_unix_s": time.time(),
            "image_count": len(images),
            "images": images,
            "text_preview": "\n".join(text_items)[:1000],
            "directory": str(directory.relative_to(self.path)),
        }
        self._observations.append(record)
        _write_json(directory / "prompt.json", {"text": text_items, "images": images})
        _write_json(self.path / "observation_index.json", self._observations)
        _append_jsonl(self.path / "history.jsonl", {"event": "observation", **record})
        return observation_id, app_inputs

    def record_call(self, *, tool: str, arguments: Any, success: bool, result: Any) -> None:
        record = {
            "call": self._call_index,
            "created_unix_s": time.time(),
            "tool": tool,
            "arguments": arguments,
            "success": success,
            "result": result,
        }
        _write_json(self.calls_path / f"{self._call_index:06d}.json", record)
        _append_jsonl(self.path / "history.jsonl", {"event": "tool_call", **record})
        self._call_index += 1

    def record_event(self, event: str, payload: Mapping[str, Any]) -> None:
        _append_jsonl(self.path / "history.jsonl", {"event": event, "created_unix_s": time.time(), **payload})

    def _require_arguments(self, arguments: Any, allowed: set[str]) -> dict[str, Any]:
        if not isinstance(arguments, Mapping):
            raise MemoryToolError("arguments must be a JSON object")
        unexpected = set(arguments) - allowed
        if unexpected:
            raise MemoryToolError(f"unexpected argument(s): {', '.join(sorted(unexpected))}")
        return dict(arguments)

    def call(self, tool: str, arguments: Any) -> list[dict[str, Any]]:
        if tool == MEMORY_LIST_TOOL:
            values = self._require_arguments(arguments, {"limit"})
            limit = values.get("limit", 20)
            if type(limit) is not int or not 1 <= limit <= 100:
                raise MemoryToolError("limit must be an integer in [1, 100]")
            records = self._observations[-limit:]
            return [
                {
                    "type": "input_text",
                    "text": json.dumps(
                        {
                            "observations": records,
                            "notes_available": self.notes_path.exists(),
                            "workspace": ".",
                        },
                        separators=(",", ":"),
                    ),
                }
            ]
        if tool == MEMORY_GET_TOOL:
            values = self._require_arguments(arguments, {"observation_id", "image_indices"})
            observation_id = values.get("observation_id")
            if type(observation_id) is not int or not 0 <= observation_id < len(self._observations):
                raise MemoryToolError("observation_id does not exist in this episode")
            directory = self.observations_path / f"{observation_id:06d}"
            manifest = json.loads((directory / "prompt.json").read_text(encoding="utf-8"))
            images = manifest["images"]
            indices = values.get("image_indices")
            if indices is None:
                if len(images) > MAX_RECALL_IMAGES:
                    raise MemoryToolError(
                        f"observation has {len(images)} images; select at most {MAX_RECALL_IMAGES} image_indices"
                    )
                indices = list(range(len(images)))
            if (
                not isinstance(indices, list)
                or len(indices) > MAX_RECALL_IMAGES
                or any(type(index) is not int or not 0 <= index < len(images) for index in indices)
                or len(set(indices)) != len(indices)
            ):
                raise MemoryToolError(f"image_indices must select at most {MAX_RECALL_IMAGES} unique images")
            content: list[dict[str, Any]] = [
                {
                    "type": "input_text",
                    "text": json.dumps(
                        {
                            "observation_id": observation_id,
                            "text": manifest["text"],
                            "selected_images": [images[index] for index in indices],
                        },
                        separators=(",", ":"),
                    ),
                }
            ]
            for index in indices:
                descriptor = images[index]
                payload = (self.path / descriptor["path"]).read_bytes()
                encoded = base64.b64encode(payload).decode("ascii")
                content.append(
                    {
                        "type": "input_image",
                        "image_url": f"data:{descriptor['mime_type']};base64,{encoded}",
                        "detail": "original",
                    }
                )
            return content
        if tool == MEMORY_HISTORY_TOOL:
            values = self._require_arguments(arguments, {"limit"})
            limit = values.get("limit", 20)
            if type(limit) is not int or not 1 <= limit <= 100:
                raise MemoryToolError("limit must be an integer in [1, 100]")
            history_path = self.path / "history.jsonl"
            if history_path.exists():
                lines = history_path.read_text(encoding="utf-8").splitlines()[-limit:]
                events = [json.loads(line) for line in lines]
            else:
                events = []
            return [{"type": "input_text", "text": json.dumps({"events": events}, separators=(",", ":"))}]
        if tool == MEMORY_READ_NOTES_TOOL:
            self._require_arguments(arguments, set())
            return [{"type": "input_text", "text": self.notes_path.read_text(encoding="utf-8")}]
        if tool == MEMORY_WRITE_NOTES_TOOL:
            values = self._require_arguments(arguments, {"text"})
            text = values.get("text")
            if not isinstance(text, str) or not text.strip():
                raise MemoryToolError("text must be a nonempty string")
            if len(text.encode("utf-8")) > MAX_NOTES_BYTES:
                raise MemoryToolError(f"notes must be at most {MAX_NOTES_BYTES} UTF-8 bytes")
            self.notes_path.write_text(text.rstrip() + "\n", encoding="utf-8")
            return [{"type": "input_text", "text": "Episode notes saved."}]
        raise MemoryToolError(f"unknown memory tool: {tool}")

