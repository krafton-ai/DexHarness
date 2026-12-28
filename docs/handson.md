# HandsOn integration

The transfer setup shares the skill library, retrieval policy, memory and decision loop with DexBench. The HandsOn adapter translates observations and actions for two ROKAE arms with Wuji Hand 1 hands. HandsOn supplies the task text in the first observation. The adapter uses this text as the task instruction.

## Environment

Use separate Python environments for the simulator and the model host.

| Component | Reference setup |
| --- | --- |
| HandsOn | [TsinghuaC3I/HandsOn](https://github.com/TsinghuaC3I/HandsOn/tree/dcdd0f66f9de6221296d2eb650a3b14cd1f59490) at `dcdd0f66`, with the observation and controller extensions below |
| Simulator and policy | Python 3.11, Isaac Sim 5.1.0.0, Isaac Lab v2.3.2, PhysX, PyTorch 2.7.0 with CUDA 12.8 |
| Policy transport | The OpenPI client from the HandsOn checkout, WebSockets 12.0 and MessagePack |
| Model host | Python 3.12, NumPy, SciPy and Pillow |

Install the matching NVIDIA runtime and Isaac Lab first. Follow the PhysX section of the [HandsOn installation guide](https://github.com/TsinghuaC3I/HandsOn/blob/dcdd0f66f9de6221296d2eb650a3b14cd1f59490/docs/installation.md).

## Install the HandsOn patch

Start at the DexHarness repository root in the Python 3.11 simulator environment. Use a separate HandsOn checkout for this integration. If you already have a clean checkout at the pinned revision, set `HANDSON_ROOT` to its absolute path and skip the clone and checkout commands. The installer refuses to overwrite custom changes to the pinned inputs.

```bash
export DEXHARNESS_ROOT="$PWD"
export HANDSON_ROOT="$(dirname "$DEXHARNESS_ROOT")/HandsOn"
git clone https://github.com/TsinghuaC3I/HandsOn.git "$HANDSON_ROOT"
git -C "$HANDSON_ROOT" checkout --detach dcdd0f66f9de6221296d2eb650a3b14cd1f59490
python benchmarks/handson/patches/verify.py "$HANDSON_ROOT" --apply
```

The [installer](../benchmarks/handson/patches/verify.py) checks the source files and runs `git apply --check` before applying the [patch](../benchmarks/handson/patches/handson.patch). It verifies the patched evaluator, six controller hooks, camera calibration, both robot XML files and the two palm meshes. Run the same command without `--apply` for a read-only check. The [HandsOn license](../benchmarks/handson/patches/LICENSE-HandsOn) accompanies the upstream code in the patch.

The simulator and the bundled OpenPI package specify different NumPy versions. Keep the simulator constraints and load the OpenPI transport modules directly from the checkout. Keep the source path available to the simulator and policy processes when launching a task.

```bash
cd "$HANDSON_ROOT"
python -m pip install -c requirements/simulator-constraints.txt -e ./handson
python -m pip install websockets==12.0 msgpack==1.2.4
export PYTHONPATH="$HANDSON_ROOT/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from openpi_client import msgpack_numpy, websocket_client_policy'
python -m handson.evaluation --check
python -m handson.robots --check
python -m handson.sim.isaaclab.render_assets --packaged-only
cd "$DEXHARNESS_ROOT"
```

Verify any additional assets required by the selected tasks. The policy and host both need access to the robot geometry and camera calibration from the same checkout.

## Run an episode

From the DexHarness root, keep the simulator environment active and set `HOST_PYTHON` to a separate Python 3.12 interpreter. Install the host packages there. The `--host-python` option takes precedence over the `python` entry in `settings.json`.

```bash
export HOST_PYTHON=/path/to/model-host/bin/python
"$HOST_PYTHON" -m pip install numpy scipy Pillow 'PyJWT[crypto]>=2.10.1,<3'
python benchmarks/handson/run.py --list
python benchmarks/handson/run.py --task T21 --host-python "$HOST_PYTHON" --dry-run
```

The CPU check sends 32 synthetic observations through the OpenPI client, the robot policy and the shared host. A scripted model calls `plan_hand` and `execute_goal`. No GPU or sign-in is needed. The task argument checks selection only. To exercise the simulator with a scripted policy, replace `--dry-run` with `--diagnostic` after installing the simulator assets. This uses up to 90 control steps and records no score.

The launcher creates separate temporary credentials for the local policy and the model host. Run all components on the same machine in a private user account. See [security and sign-in](security.md).

For a model-driven episode, copy the example settings once. Set `model` and `effort` for your account and set `python` to the absolute path of the host interpreter. Use the same sign-in as for DexBench.

```bash
test -f settings.json || cp settings.example.json settings.json
# Edit settings.json before continuing.
"$HOST_PYTHON" dexharness/login.py
python benchmarks/handson/run.py --task T21
```

The launcher accepts either a short code or the full task name from `--list`. For example, `T21` selects `t21_pass_block`. Each invocation chooses a new random seed unless you provide `--seed`. The evaluator receives the task and seed. The model receives the task prompt in the first observation.

Each run prints a new private directory under the configured state directory. Use `--output` to select a different new directory. Inspect `summary.json` for the score and `sim/RESULT.json` for the evaluator result. The launcher reports an error for incomplete evaluations. The default extended profile enables both stop mechanisms. The optional `--disable-arm-lag-stop` leaves fingertip stops enabled. Keep the observation logs and model traces private.

## What happens at each decision

1. The evaluator sends the main and two wrist RGB views, measured robot state, time remaining and ten fingertip pad loads. The simulator pauses while the model decides.
2. The model can read skills and use geometry tools. The adapter implements camera projection, triangulation and hand planning in world coordinates using the HandsOn camera and robot models.
3. One `execute_goal` covers 1–30 control steps at 30 Hz. The policy emits one 52-value command per step, right hand first. Each hand contributes palm position, a rotation vector and 20 joint targets. The simulator solves arm inverse kinematics.
4. A new decision uses fresh images. The policy requests a render at the end of a motion, and the evaluator captures the terminal state. The decision budget is 150 per episode.

## Required extensions

The extended observation interface reports remaining time and pad forces. It also supplies measured arm joints, applied joint targets and controller availability to the local planner and stop logic. Arm availability comes from the active controller. A missing controller report leaves availability unknown. The evaluator retains its own task termination and success checks.

When the model marks a hand with `expect_touch="no"`, a previously unloaded pad rising above 0.1 N can stop that hand. From the third completed control step, an absolute error of at least 0.34 rad on any joint of that arm can also stop it. The other hand can continue. Pad readings alone cannot rule out palm or finger-side contact.

## Checking a run

Verify the skill manifest and configuration on both sides. Confirm that every decision consumed fresh images, both stop mechanisms were enabled and the evaluator recorded one action per control step. Keep interrupted episodes separate from completed failures. Report the exact harness revision, model and effort, task set, observation profile and number of completed episodes. Label results as a HandsOn transfer evaluation with extended observations.
