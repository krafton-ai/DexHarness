# Run DexHarness on DexBench

Choose any of the 15 DexBench tasks. The [launcher](../benchmarks/dexbench/run.py) samples one official start state in the selected condition, or replays a row you specify. It uses the shared DexHarness control loop and the benchmark's own scoring rules. A single episode is useful for inspection. A benchmark score requires a full evaluation protocol.

## 1. Prepare DexBench

Use a Linux host with an NVIDIA GPU supported by DexBench, the NVIDIA Container Toolkit, Docker, Git, and Python 3.12. Follow the [DexBench setup guide](https://github.com/RLWRLD/DexBench/blob/dd7630f87bf8ab34a16ee1ab12bf738836060ff8/docs/Getting_Started.md) for prerequisites, dataset access, and hardware requirements. Install the Hugging Face CLI and sign in if required for the downloads.

From the DexHarness repository root, create a separate checkout for the simulator.

```bash
python3 -m pip install PyYAML numpy Pillow 'PyJWT[crypto]>=2.10.1,<3'
export DEXBENCH_ROOT="$HOME/DexBench"
git clone https://github.com/RLWRLD/DexBench.git "$DEXBENCH_ROOT"
(
    set -e
    cd "$DEXBENCH_ROOT"
    git checkout dd7630f87bf8ab34a16ee1ab12bf738836060ff8
    GIT_LFS_SKIP_SMUDGE=1 git submodule update --init submodule/isaaclab_arena
    GIT_LFS_SKIP_SMUDGE=1 git -C submodule/isaaclab_arena submodule update --init submodules/IsaacLab
    ./scripts/download_datasets.sh --eval-conditions
    ./scripts/download_assets.sh --include 'env/scene_bundle_index.json'
)
```

The filtered asset download includes the scene index and shared runtime views. DexBench imports them even for a CPU input check. The evaluation data download also installs the saved H3 starts under `outputs/db_h3_inputs`. For H3, the launcher checks these starts against the frozen rows on the host and mounts them read-only for Docker. A scored run still requires the full asset download in step 3.

If you already have the pinned checkout, set `DEXBENCH_ROOT` to its path and run any missing downloads there. A `--dexbench` flag overrides this variable. The launcher falls back to `dexbench` in `settings.json`.

## 2. Pick a task and check the inputs

```bash
python3 benchmarks/dexbench/run.py --list
python3 benchmarks/dexbench/run.py --task l1 --dry-run
python3 benchmarks/dexbench/run.py --task l1 --cell ga_s --list
```

The first command lists task IDs and available conditions. The second verifies the frozen row file, loads the task instruction, validates all 15 skills, and prepares a temporary configuration without starting a model or simulator. The third lists runs and original row ranges for L1 under spatial variation.

| Domain | Tasks |
| --- | --- |
| Retail | `r1` Fruit picking · `r2` Drink retrieval · `r3` Carton placement |
| Logistics | `l1` Conveyor picking · `l2` Conveyor loading · `l3` Invoice packing · `l4` Parcel reorientation |
| Manufacturing | `m1` Drawer insertion · `m2` Connector insertion · `m3` Bolt fastening · `m4` Threading a leg · `m5` Kit packing |
| Hotel | `h1` Dish stacking · `h2` Pouring water · `h3` Utensil retrieval |

The default condition is `train`. Each invocation samples a row uniformly across all runs in the selected condition. To replay the same selection, repeat the task and condition with the printed `--run` and `--row` values. Row indices start at zero. A dry run and a scored run sample independently unless you pass both options.

## 3. Run a scored episode

Download the simulator assets and build the [DexBench Docker image](https://github.com/RLWRLD/DexBench/blob/dd7630f87bf8ab34a16ee1ab12bf738836060ff8/docker/README.md) from the same checkout.

```bash
(
    set -e
    cd "$DEXBENCH_ROOT"
    ./scripts/download_assets.sh
    python3 docker/build.py
)
test -f settings.json || cp settings.example.json settings.json
```

In `settings.json`, set `model` to a model available to your account, `effort` to a supported reasoning effort, and `dexbench_image` to the local image tag (typically `dexbench_arena:external`). Keep `state` and `signin_home` in private directories. Use the same Python environment for the launcher and sign-in.

```bash
python3 dexharness/login.py
```

Run the next command only after accepting the applicable NVIDIA terms. A scored episode uses your model account and starts a GPU container. The local server binds to loopback. Docker uses host networking and a temporary session token. The sign-in directory stays on the host.

```bash
ACCEPT_EULA=Y python3 benchmarks/dexbench/run.py --task l1
```

The launcher prints the output directory under `$DEXBENCH_ROOT/outputs/dexharness/` and reads the simulator's episode result. Both a completed success and a completed failure exit normally. A missing or ambiguous result raises an error.

- `selection.json` records the task, condition, original run and row, model settings, and hashes for the selected row, task instruction, and skill manifest.
- `experiment.yaml` and `rows/` record the simulator input. The exported file contains one row, so its local replay index is always zero.
- `arena/` contains the simulator output. `server.log` and the model traces under `state/dexbench/` may contain sensitive run data. Keep these files private.

## What the adapter changes

The [robot policy](../dexharness/robot_side/robot_harness_dexbench/policy.py) supplies camera observations, fingertip feedback, and motion controls in the robot's torso frame. For a hand marked with `expect_touch="no"`, the policy monitors fingertip contacts and arm tracking error. The arm threshold is 0.09 rad. [HandsOn](handson.md) uses its own robot calibration.

The [task instruction map](../benchmarks/dexbench/v1.0/recipes.json) points to the instructions provided by DexBench for H1, L2, and R2. This repository includes the other 12 task instructions. DexBench also provides one for M1, but we use our own. A **task instruction** tells the model what to do. A **skill** provides guidance on how to do it, which the model can retrieve from the [skill library](skills.md).
