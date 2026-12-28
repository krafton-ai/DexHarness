"""Run one HandsOn episode, or test the full control transport on CPU."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess as sp
import sys
import tempfile
import time

from patches.verify import verify_patched

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
CORE = REPO / "dexharness"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ready(path, proc, *, as_json=False, timeout=60):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if path.is_file():
            try:
                return read(path) if as_json else int(path.read_text())
            except ValueError:
                pass  # A producer may still be writing a small metadata file.
        if proc.poll() is not None:
            raise RuntimeError(f"Process exited before {path.name} was ready. Check the output logs.")
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for {path.name}")


@contextmanager
def child(cmd, cwd, env, log):
    with log.open("x") as stream:
        proc = sp.Popen(cmd, cwd=cwd, env=env, start_new_session=True, stdout=stream, stderr=sp.STDOUT)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=12)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                except ProcessLookupError:
                    proc.wait()


def replay(port, folder, source, key_file):
    """Send synthetic or recorded observations to the real policy over OpenPI."""
    import numpy as np
    from handson.evaluation.policy import PolicyClient
    if source:
        with np.load(source, allow_pickle=False) as data:
            state = data["state"].astype(np.float32)
            images = {k: data["front" if k == "main" else k] for k in ("main", "wrist_left", "wrist_right")}
    else:
        state = np.zeros(52, dtype=np.float32)
        state[:6] = [-0.41, -0.40, 1.0, 0.35, 1.54, -0.35]
        state[26:32] = [-0.41, 0.40, 1.0, -0.35, 1.54, 0.35]
        images = {k: np.full((360, 640, 3), 128, dtype=np.uint8) for k in ("main", "wrist_left", "wrist_right")}
    out = folder / "replay"
    out.mkdir()
    client = PolicyClient(dict(transport="openpi_websocket", host="127.0.0.1", port=port, policy_key_file=str(key_file),
                               action_horizon=1, prompt="Diagnostic replay. No task score."), out)
    client.start()
    fresh = True
    try:
        for i in range(32):
            extra = dict(images_fresh=np.asarray(fresh), image_step=np.asarray(i),
                         time_left_s=np.asarray((90 - i) / 30), pad_force_N=np.zeros(10),
                         arm_joint_pos=np.zeros(14), arm_joint_target=np.zeros(14),
                         arm_control_enabled=np.ones(2, dtype=np.int8))
            if 5 <= i <= 7:
                extra["pad_force_N"][1] = 0.7
            commands = client.predict(state, images, i, 0, extra=extra, fresh=fresh)
            if commands.shape != (1, 52) or not np.isfinite(commands).all():
                raise RuntimeError("Expected one finite EEF52 command")
            state = commands[0].astype(np.float32)
            fresh = client.render_next()
    finally:
        client.close()
        client.transport.client._ws.close()
    return dict(steps=32, mode="dry-run", score=None, complete_evaluation_episode=False)


def simulate(args, folder, checkout, port, env, host, robot):
    cmd = [sys.executable, "-m", "handson.evaluation", "--task", args.task,
           "--seed", str(args.seed), "--physics-backend", "physx", "--host", "127.0.0.1",
           "--port", str(port), "--action-horizon", "1", "--render-stride", "1",
           "--output", str(folder / "sim")]
    if args.diagnostic:
        cmd.extend(["--max-policy-steps", "90"])
    with child(cmd, checkout, env, folder / "sim.log") as sim:
        while sim.poll() is None:
            if robot.poll() is not None or host.poll() is not None:
                raise RuntimeError("Policy or model host exited during simulation")
            time.sleep(0.5)
        if sim.returncode:
            raise RuntimeError("HandsOn evaluation failed. Check host.log for sign-in and model errors, "
                               f"then robot.log and sim.log in {folder}")
    result = read(folder / "sim/RESULT.json")
    if (result["task"] != args.task or result["seed"] != args.seed or result["actions"] != result["steps"]
            or result["physics_backend"] != "physx"):
        raise RuntimeError("Simulator metadata differs from the requested episode")
    summary = {k: result[k] for k in ("steps", "stop_reason", "complete_evaluation_episode", "physics_backend")}
    if args.diagnostic:
        if result["counts_as_formal_trial"]:
            raise RuntimeError("Diagnostic unexpectedly counted as a trial")
        return dict(summary, mode="diagnostic", score=None)
    if not summary["complete_evaluation_episode"] or not isinstance(result["success"], bool):
        raise RuntimeError("Incomplete episode. No score recorded.")
    return dict(summary, mode="evaluate", score=result["success"])


def run(args, cfg, settings, checkout, folder, paths):
    offline = args.dry_run or args.diagnostic
    adapter = read(ROOT / "interface/handson.json")
    lag = adapter["arm_lag_stop"] and not args.disable_arm_lag_stop
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("EXT_HANDSON_", "HARNESS_", "DEX_HARNESS_", "OPENAI_", "ROBOT_HARNESS_"))}
    env.update(HANDSON_ROOT=str(checkout), PYTHONPATH=os.pathsep.join(paths),
               OPENBLAS_NUM_THREADS="1", PORT_PROFILE="extended",
               EXT_HANDSON_ARM_JOINTS="1", EXT_HANDSON_PAD_FORCES="1",
               EXT_HANDSON_TIME_LEFT="1", EXT_HANDSON_RENDER_ON_REQUEST="1")
    host_py = args.host_python or settings.get("python") or sys.executable
    if offline and not args.host_python and (not settings.get("python") or str(host_py).startswith("/path/to/")):
        host_py = sys.executable
    host_py = str(Path(host_py).expanduser().absolute())
    if not Path(host_py).is_file():
        raise ValueError("Select a Python 3.12 model environment with --host-python or settings.json")
    if sp.run([host_py, "-c", "import sys; sys.exit(sys.version_info < (3, 12))"]).returncode:
        raise ValueError("Set --host-python to a Python 3.12 interpreter for the shared host")
    model = args.model or settings.get("model")
    effort = args.effort or settings.get("effort", "medium")
    if not offline and (not model or model == "YOUR_MODEL"):
        raise ValueError("Set model in settings.json or supply --model")
    if not cfg.is_file():
        if not offline:
            raise ValueError("Create settings.json and run the login command first")
        cfg = REPO / "settings.example.json"
    manifest = hashlib.sha256((CORE / "skills/manifest.json").read_bytes()).hexdigest()
    config = dict(task=args.task, seed=args.seed, model=None if offline else model, effort=effort,
                  profile="extended", arm_lag_stop=lag, stop_arm_rad=adapter["stop_arm_rad"],
                  skills_sha256=manifest, offline=offline)
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    with ExitStack() as stack:
        token = folder / "host.token"
        policy_key = folder / "policy.token"
        for key in (token, policy_key):
            stack.callback(key.unlink, missing_ok=True)
            key.write_text(secrets.token_urlsafe(32))
        signin = os.environ.get("DEX_HARNESS_SIGNIN") or settings.get("signin_home") or "~/.config/dex-harness"
        host_env = dict(env, ROBOT_HARNESS_SETTINGS=str(cfg), HARNESS_TOKEN_FILE=str(token),
                        HARNESS_ROOT=str(folder / "episodes"), HARNESS_MODEL="offline" if offline else model,
                        HARNESS_EFFORT=effort, DEX_HARNESS_SIGNIN=str(Path(signin).expanduser().resolve()))
        host_env.pop("PYTHONPATH", None)
        if not offline and not (Path(host_env["DEX_HARNESS_SIGNIN"]) / "chatgpt-signin.json").is_file():
            raise ValueError("Run dexharness/login.py before starting an evaluation")
        hp = folder / "host.port"
        hcmd = [host_py, "-m", "handson_robot.host", "--ready", str(hp)]
        if offline:
            host_env.update(DEX_HARNESS_SIGNIN=str(folder / "no-login"))
            hcmd.append("--offline")
        host = stack.enter_context(child(hcmd, ROOT, host_env, folder / "host.log"))
        url = f"http://127.0.0.1:{ready(hp, host)}"
        rdir = folder / "robot"
        rcmd = [sys.executable, "-m", "handson_robot.server", "--harness", str(ROOT / "interface"),
                "--policy-key-file", str(policy_key),
                "--server-url", url, "--port", "0", "--profile", "extended",
                "--token-file", str(token), "--log-dir", str(rdir)]
        if args.disable_arm_lag_stop:
            rcmd.append("--disable-arm-lag-stop")
        robot = stack.enter_context(child(rcmd, ROOT, env, folder / "robot.log"))
        info = ready(rdir / "server.json", robot, as_json=True)
        if (info["profile"] != "extended" or not info["pad_forces_wanted"]
                or not info["unexpected_contact_stop"] or info["arm_lag_stop"] != lag):
            raise RuntimeError("Robot and host settings disagree")
        port = info["port"]
        if args.dry_run:
            result = replay(port, folder, args.observation, policy_key)
        else:
            sim_env = dict(env, EXT_HANDSON_POLICY_KEY_FILE=str(policy_key))
            result = simulate(args, folder, checkout, port, sim_env, host, robot)
        closed = ready(folder / "episodes/handson/astra/episode_000000/env_000/attempt_000/closed.json",
                       host, as_json=True, timeout=30)
        trace = [json.loads(x) for x in (rdir / "steps_ep000.jsonl").read_text().splitlines()]
        if len(trace) != result["steps"] or any(x["decided"] and not x["images_fresh"] for x in trace):
            raise RuntimeError("Step count or image freshness mismatch")
        if closed["harness"]["skills_sha256"] != manifest or not closed["turns"]:
            raise RuntimeError("Skill digest mismatch or missing decisions")
        result.update(config, decisions=closed["turns"], requests=closed["requests"])
        (folder / "summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", help="HandsOn task name or short code, e.g. T21")
    parser.add_argument("--list", action="store_true", help="List PhysX tasks")
    parser.add_argument("--seed", type=int, help="Optional episode seed. Default is random.")
    parser.add_argument("--handson", type=Path, help="Path to the patched HandsOn checkout")
    parser.add_argument("--host-python", help="Python interpreter for the DexHarness model host")
    parser.add_argument("--model")
    parser.add_argument("--effort")
    parser.add_argument("--output", type=Path, help="New directory to create for one episode")
    parser.add_argument("--disable-arm-lag-stop", action="store_true", help="Keep fingertip stops only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="CPU transport check with a scripted model and synthetic observations")
    mode.add_argument("--diagnostic", action="store_true", help="Run up to 90 simulation steps without model calls or scoring")
    parser.add_argument("--observation", type=Path, help="Recorded NPZ input for --dry-run")
    args = parser.parse_args()
    cfg = Path(os.environ.get("ROBOT_HARNESS_SETTINGS", REPO / "settings.json")).expanduser().resolve()
    settings = read(cfg) if cfg.is_file() else {}
    source = args.handson or os.environ.get("HANDSON_ROOT") or settings.get("handson")
    if not source:
        parser.error("Set HANDSON_ROOT or use --handson to select the HandsOn checkout")
    checkout = Path(source).expanduser().resolve(strict=True)
    verify_patched(checkout)
    paths = [str(checkout / "handson"), str(checkout / "openpi/packages/openpi-client/src")]
    if os.environ.get("PYTHONPATH"):
        paths.extend(str(Path(p).resolve()) for p in os.environ["PYTHONPATH"].split(os.pathsep) if p)
    sys.path[:0] = paths
    from handson.evaluation.backends import supported_tasks
    import handson
    if not Path(handson.__file__).resolve().is_relative_to(checkout):
        parser.error("The installed HandsOn differs from --handson")
    tasks = supported_tasks("physx")
    if args.list:
        print("\n".join(tasks))
        return
    candidates = [t for t in tasks if args.task and args.task.lower() in (t, t.split("_")[0])]
    if len(candidates) != 1:
        parser.error("Choose a single task from --list")
    args.task = candidates[0]
    if args.observation and not args.dry_run:
        parser.error("--observation requires --dry-run")
    if args.seed is None and not args.dry_run:
        args.seed = secrets.randbelow(2**31)
    if args.seed is not None and not 0 <= args.seed < 2**31:
        parser.error("Expected a seed in [0, 2**31)")
    if args.output:
        folder = args.output.expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=False)
    else:
        root = Path(settings.get("state", "~/.local/state/dexharness")).expanduser().resolve() / "handson"
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=args.task + "-", dir=root))
    print(f"Episode directory   {folder}", flush=True)
    run(args, cfg, settings, checkout, folder, paths)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        main()
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        sys.exit(f"Cannot run HandsOn. {exc}")
