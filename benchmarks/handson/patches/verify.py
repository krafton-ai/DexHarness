"""Verify the HandsOn adapter inputs. Pass --apply once on a clean checkout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "files.json").read_text(encoding="utf-8"))
PATCH = HERE / "handson.patch"


def _differences(root, version):
    """Detect local changes, missing inputs, symlinks and unexpected added files."""
    changes = []
    for name, expected in LOCK["files"].items():
        path = root / name
        if path.resolve() != path or (path.exists() and not path.is_file()):
            changes.append(name)
            continue
        digest = sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if digest != expected[version]:
            changes.append(name)
    return changes


def verify_patched(root: Path) -> None:
    """Validate the installed evaluator, controller hooks, camera contract and robot XMLs."""
    changes = _differences(Path(root).resolve(), "patched")
    if changes:
        raise ValueError("Missing or changed HandsOn inputs. Run patches/verify.py with --apply on a "
                         "clean checkout.\n  " + "\n  ".join(changes))


def apply_patch(root: Path) -> None:
    root = Path(root).resolve(strict=True)
    if not _differences(root, "patched"):
        return
    git = ["git", "-C", str(root)]
    top = subprocess.check_output([*git, "rev-parse", "--show-toplevel"], text=True).strip()
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if Path(top).resolve() != root or revision != LOCK["revision"]:
        raise ValueError(f"Use the root of HandsOn at {LOCK['revision']}")
    changes = _differences(root, "upstream")
    if changes:
        raise ValueError("Refusing to patch changed HandsOn inputs\n  " + "\n  ".join(changes))
    data = PATCH.read_bytes()
    if sha256(data).hexdigest() != LOCK["patch_sha256"]:
        raise ValueError("The HandsOn patch differs from the release manifest")
    for options in (["--check"], []):
        subprocess.run([*git, "apply", "--whitespace=error-all", *options, "-"],
                       input=data, check=True)
    verify_patched(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Path to the HandsOn checkout")
    parser.add_argument("--apply", action="store_true", help="Check and apply the extension patch")
    args = parser.parse_args()
    try:
        if args.apply:
            apply_patch(args.root)
        else:
            verify_patched(args.root)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {len(LOCK['files'])} HandsOn adapter inputs.")


if __name__ == "__main__":
    main()
