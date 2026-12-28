"""Check the release inputs locally, without starting a simulator or a model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "dexharness"
sys.path.insert(0, str(HARNESS))
from skill_library import SkillLibrary


def require(test, message):
    if not test:
        raise ValueError(message)


def check_skills():
    folder = HARNESS / "skills"
    library = SkillLibrary(folder)
    names = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    require(len(names) == 15 and all(library.read(k) for k in names), "Expected 15 skills")
    print("Validated 15 skill bodies and the shared index.")


def check_recipes(checkout):
    base = ROOT / "benchmarks/dexbench/v1.0"
    records = json.loads((base / "recipes.json").read_text(encoding="utf-8"))
    tasks = {f"{prefix}{i+1}" for prefix, n in zip("rlmh", (3, 4, 5, 3)) for i in range(n)}
    require(set(records) == tasks, "Expected all 15 DexBench task IDs")
    official = {"r2", "l2", "h1"}
    for task, spec in records.items():
        if task in official:
            require(spec["task_recipe"] == f"db_{task}" and spec["recipe_file"] == "", task)
            if checkout is None:
                continue
            folder = checkout / "source/dexbench_arena/dexbench_arena_vlm_agent/task_recipes"
            path = folder / f"db_{task}.txt"
        else:
            require(spec["task_recipe"] == "" and spec["recipe_file"] == f"recipes/db_{task}.txt", task)
            path = base / spec["recipe_file"]
        require(hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"], f"Task instruction mismatch in {path}")
    print("Validated the task mapping and 12 bundled DexBench task instructions.")
    print("Validated 3 task instructions provided by DexBench." if checkout else "Skipped 3 task instructions provided by DexBench. Supply --dexbench to check them.")


def check_scene_inputs(checkout):
    assets = checkout / "assets"
    index = assets / "env/scene_bundle_index.json"
    hint = "In DexBench run ./scripts/download_assets.sh --include 'env/scene_bundle_index.json'"
    require(index.is_file(), f"Missing shared scene index. {hint}")
    sources = json.loads(index.read_text(encoding="utf-8"))["sources"]
    require(sources and all((assets / item["view"]).is_file() for item in sources.values()),
            f"Missing shared scene views. {hint}")
    print("Verified the DexBench scene index and shared runtime views.")


def check_handson(checkout):
    if checkout is None:
        print("Skipped the HandsOn checkout. Supply --handson to check the patched files.")
        return
    sys.path.insert(0, str(ROOT / "benchmarks/handson"))
    from patches.verify import verify_patched
    verify_patched(checkout)
    print("Verified the HandsOn evaluator, controller hooks, camera contract and robot geometry.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dexbench", type=Path, help="Path to a local DexBench checkout")
    parser.add_argument("--handson", type=Path, help="Path to a patched HandsOn checkout")
    args = parser.parse_args()
    try:
        check_skills()
        check_recipes(args.dexbench)
        if args.dexbench:
            check_scene_inputs(args.dexbench)
        check_handson(args.handson)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        parser.exit(1, f"Input check failed. {exc}\n")
