"""One read-only catalogue per server, shared across tasks and episodes."""
import hashlib
import json
from pathlib import Path
import re

INSTRUCTION = ("Before acting, review the available skills. If a skill matches the current task, "
               "call `read_skill(name)` to read its guidance before planning your first action. "
               "If no skill matches, read all the skills instead.")


def render_index(records):
    lines = ["## Available skills", ""]
    for name, record in sorted(records.items()):
        summary = record["description"]
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) or name == "index":
            raise ValueError("Invalid skill name")
        if not summary.strip() or len(summary.splitlines()) != 1:
            raise ValueError("Invalid skill description")
        lines.append(f"- `{name}` — {summary}")
    return "\n".join(lines) + "\n"


class SkillLibrary:
    """Validate once and pin the text for the lifetime of the serving process."""

    def __init__(self, directory: Path):
        if directory.is_symlink() or any(p.is_symlink() for p in directory.iterdir()):
            raise ValueError("Linked skill files are not supported")
        raw_manifest = (directory / "manifest.json").read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
        records = json.loads(raw_manifest)
        self.index = render_index(records)
        if (directory / "index.md").read_text(encoding="utf-8") != self.index:
            raise ValueError("Skill index and manifest disagree")
        if {p.stem for p in directory.glob("*.md")} != {"index", *records}:
            raise ValueError("Unregistered or missing skill")
        self._texts = {}
        for name, record in records.items():
            raw = (directory / f"{name}.md").read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["sha256"] or not raw.strip():
                raise ValueError(f"Invalid skill content for {name}")
            self._texts[name] = raw.decode("utf-8").strip()

    def instructions(self, base):
        return f"{base}\n\n{INSTRUCTION}\n\n{self.index.strip()}"

    def read(self, name):
        # Model input only indexes pinned text. It never becomes a path.
        if not isinstance(name, str) or name not in self._texts:
            raise ValueError("Use an exact name from Available skills")
        return self._texts[name]
