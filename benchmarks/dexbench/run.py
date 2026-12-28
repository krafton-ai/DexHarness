#!/usr/bin/env python3
"""Run one selectable DexBench episode using the shared DexHarness server."""
import argparse
import pwd
import grp
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import secrets
import socket
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARNESS = ROOT / "dexharness"
RECIPES = HERE / "v1.0"
CONFIG = Path(os.environ.get("ROBOT_HARNESS_SETTINGS", ROOT / "settings.json")).expanduser().resolve()
BENCHMARK = Path("scripts/evaluation/experiment_configs/benchmark")
MOUNT = "/workspaces/dexbench_arena"
H3_INPUTS = Path("outputs/db_h3_inputs")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def arguments():
    settings = load(CONFIG) if CONFIG.is_file() else {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dexbench", default=os.getenv("DEXBENCH_ROOT") or settings.get("dexbench"),
                        help="path to the DexBench checkout")
    parser.add_argument("--image", default=settings.get("dexbench_image"), help="local DexBench Docker image")
    parser.add_argument("--model", default=settings.get("model"))
    parser.add_argument("--effort", default=settings.get("effort", "medium"))
    parser.add_argument("--task", type=str.lower, choices=sorted(load(RECIPES / "recipes.json")))
    parser.add_argument("--cell", default="train", help="evaluation condition, e.g. train or ga_s")
    parser.add_argument("--run", help="DexBench run name in this cell")
    parser.add_argument("--row", type=int, help="zero-based index in the original run file (requires --run)")
    parser.add_argument("--list", action="store_true", help="list tasks and cells, or runs for --task and --cell")
    parser.add_argument("--dry-run", action="store_true", help="verify inputs and compose one episode without Docker")
    args = parser.parse_args()
    if not args.task and not args.list:
        parser.error("select --task or use --list")
    if args.row is not None and args.run is None:
        parser.error("--row requires --run")
    if not args.dexbench or not (Path(args.dexbench).expanduser() / BENCHMARK / "benchmark_manifest.json").is_file():
        parser.error("set --dexbench or settings.json dexbench to the DexBench checkout")
    return args, settings


def choose(args, tasks):
    if not args.task:
        for name, task in sorted(tasks.items()):
            if name in load(RECIPES / "recipes.json"):
                print(name, *task["cells"])
        return
    cells = tasks[args.task]["cells"]
    require(args.cell in cells, f"Choose a cell for {args.task} from {list(cells)}")
    runs = cells[args.cell]["rows"]
    if args.list:
        for run, data in runs.items():
            print(run, f"rows 0..{data['rows']-1}")
        return
    require(args.run is None or args.run in runs, "Unknown run. See --task TASK --cell CELL --list")
    candidates = [(k, i) for k, v in runs.items() if args.run is None or k == args.run
                  for i in range(v["rows"]) if args.row is None or i == args.row]
    require(candidates, "No matching row. Check the zero-based range with --list")
    return random.SystemRandom().choice(candidates)


def check_h3_inputs(bench, cell, run, expected_digest):
    """Rebuild the run's row digest using DexBench's saved-start selection."""
    from dexbench_arena.evaluation.artifacts import jsonl_bytes
    from dexbench_arena.evaluation.h3_eval_inputs import SELECTION, cell_rows

    try:
        rows = cell_rows(bench / H3_INPUTS, load(SELECTION), cell, verify_assets=False)
        require(hashlib.sha256(jsonl_bytes(rows[run])).hexdigest() == expected_digest,
                "H3 starts differ from the frozen row file")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Missing or invalid H3 saved starts. In DexBench run "
                         "./scripts/download_datasets.sh --eval-conditions") from exc


def prepare(bench, args, run, row, out, target, port):
    """Use the benchmark's own frozen-row writer, camera defaults and task scoring overrides."""
    import yaml
    sys.path[:0] = [str(bench / "source/dexbench_arena"), str(HARNESS)]
    try:
        from dexbench_arena.benchmark.frozen import write_rows
        from dexbench_arena.benchmark.models import MODEL_ENVIRONMENT
        from dexbench_arena.benchmark.spec import TASKS_BY_NAME
    except FileNotFoundError as exc:
        if not str(exc).startswith(("Integrated scene index is missing", "Integrated runtime view is missing")):
            raise
        raise ValueError(
            "Missing shared scene files. In the DexBench checkout run "
            "./scripts/download_assets.sh --include 'env/scene_bundle_index.json'"
        ) from exc
    from skill_library import SkillLibrary

    library = SkillLibrary(HARNESS / "skills")
    cfg = yaml.safe_load((bench / BENCHMARK / f"db_{args.task}_eval_{args.cell}.yaml").read_text())
    r = cfg["runs"][run]
    builder = r["environment_builder"]
    source = builder["recorded_variation_samples_path"]
    frozen = bench / "source/dexbench_arena/dexbench_arena/benchmark/frozen"
    pin = load(frozen / f"db_{args.task}.json")[source]
    require((bench / source).is_file(), "Missing evaluation conditions. Run ./scripts/download_datasets.sh --eval-conditions in DexBench")
    original = (bench / source).read_bytes()
    require(hashlib.sha256(original).hexdigest() == pin["sha256"], "Frozen row file differs from DexBench")
    require(len(original.splitlines()) == pin["rows"], "Frozen row count differs from DexBench")
    if args.task == "h3":
        check_h3_inputs(bench, args.cell, run, pin["sha256"])
    sliced = write_rows(source, [row], out / "rows" / "episode.jsonl", root=bench)
    require(sliced["source_sha256"] == pin["sha256"], "Row file changed during selection")
    builder["recorded_variation_samples_path"] = str(target / "rows" / "episode.jsonl")
    r["environment"] = {**r.get("environment", {}), **MODEL_ENVIRONMENT,
                        **TASKS_BY_NAME[args.task].scoring_environment, "record_dataset": True}
    spec = load(RECIPES / "recipes.json")[args.task]
    local = spec["recipe_file"]
    path = (RECIPES / local if local else bench / "source/dexbench_arena/dexbench_arena_vlm_agent/task_recipes"
            / (spec["task_recipe"] + ".txt"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest == spec["sha256"], "Task instruction digest mismatch")
    r["policy"] = {
        "type": "robot_harness_dexbench.policy.HarnessPolicy",
        "task_recipe": spec["task_recipe"], "recipe_file": f"/recipes/{Path(local).name}" if local else "",
        "policy_device": "cpu", "model": args.model, "reasoning_effort": args.effort,
        "server_url": f"http://127.0.0.1:{port}", "run_name": f"{target.name}/{run}",
        **load(HARNESS / "dexbench.json"),
    }
    cfg["runs"] = {run: r}
    (out / "experiment.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    selection = dict(task=args.task, cell=args.cell, run=run, row=row, row_sha256=sliced["sha256"],
                     skill_manifest_sha256=library.manifest_sha256, recipe_sha256=digest,
                     model=args.model, effort=args.effort, image=args.image)
    (out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(f"--task {args.task} --cell {args.cell} --run {run} --row {row}", flush=True)


def docker_command(args, bench, out, target, home, token, name):
    uid, gid = os.getuid(), os.getgid()
    user = pwd.getpwuid(uid).pw_name
    cmd = ["docker", "run", "--rm", "--pull=never", "--name", name, "--gpus", "all", "--network", "host", "--ipc", "host"]
    for key, val in dict(ACCEPT_EULA="Y", DOCKER_RUN_USER_NAME=user, DOCKER_RUN_USER_ID=uid,
                         DOCKER_RUN_GROUP_NAME=grp.getgrgid(gid).gr_name, DOCKER_RUN_GROUP_ID=gid).items():
        cmd.extend(["-e", f"{key}={val}"])
    mounts = [
        (home, f"/home/{user}", True), (bench / "assets", f"{MOUNT}/assets", False),
        # R1 layouts and parts-bin clutter live beside the frozen condition rows.
        (bench / "outputs/db_conditions", f"{MOUNT}/outputs/db_conditions", False),
        (out, f"{MOUNT}/{target}", True),
        (HARNESS, "/harness", False), (RECIPES / "recipes", "/recipes", False),
        (token, "/run/harness_token", False),
    ]
    if args.task == "h3":
        mounts.append((bench / H3_INPUTS, f"{MOUNT}/{H3_INPUTS}", False))
    for src, dst, writable in mounts:
        require("," not in str(src), "Docker bind paths must not contain commas")
        cmd.extend(["--mount", f"type=bind,src={src},dst={dst}" + ("" if writable else ",readonly")])
    return cmd + [args.image, f"cd {MOUNT} && export PYTHONPATH=/harness/robot_side:/harness:$PYTHONPATH && "
                  f"/isaac-sim/python.sh scripts/evaluation/experiment_runner.py --viz none --record_camera_video "
                  f"--experiment_output_directory {target}/arena --experiment_config {target}/experiment.yaml"]


def close_session(port, token):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", "/close", b"{}", {"Authorization": "Bearer " + token})
        response = conn.getresponse()
        require(response.status == 200, "Unexpected response from local model server")
        response.read()
    finally:
        conn.close()


def launch(args, settings, bench, run, row):
    require(sys.version_info >= (3, 12), "Use Python 3.12 for the shared model host")
    require(CONFIG.is_file(), "Copy settings.example.json to settings.json and configure it")
    require(os.getenv("ACCEPT_EULA") == "Y", "Set ACCEPT_EULA=Y only after accepting the applicable NVIDIA terms")
    require(args.image and not args.image.startswith(("-", "YOUR_")), "Specify a local DexBench image with --image")
    require(args.model and not args.model.startswith("YOUR_"), "Set --model or the model field in settings.json")
    require((bench / "assets").is_dir(), "Download the official DexBench assets first")
    signin = Path(os.getenv("DEX_HARNESS_SIGNIN") or settings.get("signin_home") or "~/.config/dex-harness").expanduser()
    require((signin / "chatgpt-signin.json").is_file(), "Sign in with dexharness/login.py first")
    state = Path(settings["state"]).expanduser().resolve() / "dexbench"
    name = "dexharness-" + secrets.token_hex(8)
    target = Path("outputs/dexharness") / name
    out = bench / target
    out.mkdir(parents=True)
    print(f"Output directory  {out}", flush=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    prepare(bench, args, run, row, out, target, port)
    home = state / "docker-home"
    home.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, (out / "server.log").open("w") as log:
        token = Path(tmp) / "token"
        value = secrets.token_hex(32)
        token.write_text(value)
        cmd = docker_command(args, bench, out, target, home, token, name)
        env = dict(os.environ, HARNESS_TOKEN_FILE=str(token), HARNESS_ROOT=str(state / name / "episodes"),
                   HARNESS_MODEL=args.model, HARNESS_EFFORT=args.effort, DEX_HARNESS_SIGNIN=str(signin),
                   ROBOT_HARNESS_SETTINGS=str(CONFIG))
        server = subprocess.Popen([sys.executable, "-B", "-u", str(HARNESS / "server.py"), str(port)],
                                  env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(150):
                require(server.poll() is None, f"Model server exited. Check {out / 'server.log'}")
                try:
                    close_session(port, value)
                    break
                except ConnectionRefusedError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Timed out starting the model server")
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"The DexBench container exited with status {exc.returncode}. Check the output above, and "
                                   f"{out / 'server.log'} for sign-in and model errors") from None
            except KeyboardInterrupt:
                subprocess.run(["docker", "stop", "-t", "5", name], capture_output=True)
                raise
            finally:
                close_session(port, value)
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    results = [json.loads(line) for f in (out / "arena").glob("*/episode_results_rebuild*.jsonl")
               for line in f.read_text().splitlines() if line.strip()]
    require(len(results) == 1 and type(results[0].get("success")) is bool,
            f"Missing or ambiguous result. Inspect {out / 'arena'} and {out / 'server.log'}")
    print("Success" if results[0]["success"] else "Failure")


def main():
    os.umask(0o077)
    args, settings = arguments()
    bench = Path(args.dexbench).expanduser().resolve()
    pair = choose(args, load(bench / BENCHMARK / "benchmark_manifest.json")["tasks"])
    if pair is None:
        return
    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            prepare(bench, args, *pair, Path(tmp), Path("outputs/dexharness/preview"), 0)
        print("Input check passed. No simulator or model was started.")
    else:
        launch(args, settings, bench, *pair)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError, ImportError, subprocess.CalledProcessError) as error:
        sys.exit(f"DexBench launcher failed — {error}")
