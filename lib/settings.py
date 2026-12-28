"""Settings of this machine, read from settings.json (never committed)."""
import json, os, subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
FILE = Path(os.environ.get("ROBOT_HARNESS_SETTINGS", REPO / "settings.json"))
if not FILE.is_file(): sys.exit(f"{FILE} is missing: copy settings.example.json to settings.json and fill it in")
S = json.loads(FILE.read_text())


def commit():
    """The code that runs: commit, and whether files differ from it. Without a Git checkout, "dirty" is null."""
    g = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    head = g("rev-parse", "HEAD")
    return {"commit": head, "dirty": bool(g("status", "--porcelain")) if head else None}
