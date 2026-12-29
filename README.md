<p align="center">
  <a href="./assets/dexharness-demo.mp4"><img src="./assets/dexharness-preview.webp" width="100%" alt="DexHarness in DexBench, HandsOn, and on a real robot. Watch the 47-second demo across nine tasks."></a>
</p>

<h1 align="center">DexHarness: Harness&nbsp;Learning for Dexterous&nbsp;Manipulation</h1>

<div align="center">

[<img src="./assets/link-blog.svg" alt="KRAFTON AI Blog" height="24">](https://krafton.ai/blog/dexharness/)
[<img src="./assets/link-paper.svg" alt="Paper · Technical report" height="24">][paper]
[<img src="./assets/link-dexbench.svg" alt="DexBench website" height="24">](https://dexbench.ai/)
[<img src="./assets/link-handson.svg" alt="HandsOn website" height="24">](https://llltttwww.github.io/HandsOn-website/)
[<img src="./assets/link-license.svg" alt="License · Apache 2.0" height="24">](./LICENSE)

</div>
<p align="center">
  <a href="#results">Results</a> ·
  <a href="#method">Method</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#code-overview">Code</a> ·
  <a href="#citation">Cite</a>
</p>

**DexHarness** lets a language model control dexterous robot hands directly. The model uses camera images and sensor feedback to specify end-effector poses and 3D fingertip targets.

On DexBench, **DexHarness** raises GPT-6.3 Astra’s success rate from **44.7%** with the Base Harness to **76.3%**. The strongest action model, **OpenWAM alpha**, scores 24.8%.

🧪 What can DexHarness do on other benchmarks? **[Try it on yours →](./docs/transfer.md)**

## Results

![Success rates with Base Harness and DexHarness. On DexBench, GPT-6.3 Astra improves from 44.7% to 76.3% and GPT-6.2 Astra from 19.7% to 42.3%. On HandsOn, GPT-6.3 Astra improves from 56.3% to 67.5%. On a real-world robot, it improves from 40% to 70%.](./assets/results.png)

*On DexBench, both Astra models used the same subset of the generalization split (15 tasks × 20 scenes). Published action model scores cover the full split. Without further training, we evaluated each harness on HandsOn (8 tasks × 10 episodes) and a real-world robot (2 tasks × 5 trials).*

<table>
<tr>
  <td align="center" valign="top">
    <details name="task-results">
      <summary><strong>DexBench</strong></summary>
      <img src="./assets/dexbench-63.png" alt="DexBench with GPT-6.3 Astra. Eleven tasks improved and four tied. The largest gain was on conveyor picking, from 5% to 95%.">
      <img src="./assets/dexbench-62.png" alt="DexBench with GPT-6.2 Astra. Eleven tasks improved, two tied, and two declined.">
    </details>
  </td>
  <td align="center" valign="top">
    <details name="task-results">
      <summary><strong>HandsOn</strong></summary>
      <img src="./assets/handson-63.png" alt="HandsOn with GPT-6.3 Astra. Five tasks improved, two tied, and one declined. Pass Block rose from 30% to 70%, while Pour Seasonings fell from 100% to 90%.">
    </details>
  </td>
  <td align="center" valign="top">
    <details name="task-results">
      <summary><strong>Real-World Robot</strong></summary>
      <img src="./assets/real-world-robot.png" alt="Real-world trials with GPT-6.3 Astra. Shelf Placement improved from 3/5 to 5/5 and Peg Insertion from 1/5 to 2/5.">
    </details>
  </td>
</tr>
</table>

## Method

<p align="center"><picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="./assets/dexharness-overview-static.svg">
  <img src="./assets/dexharness-overview.svg" width="100%" alt="How DexHarness learns. Pre-training adds general instructions and tools to the robot interface. Post-training develops one skill per task. The model selects from a shared library of 15 skills.">
</picture></p>

Our goal is to train a **single harness** that enables a language model to perform a wide range of dexterous manipulation tasks. A coding agent reviews rollout traces and refines the harness’s code and prompts while the model weights stay frozen. We call this process **harness learning**.

- **Pre-training** develops [shared instructions](./dexharness/prompt_rules.md) and [reusable tools](./dexharness/server.py) across tasks.
- **Post-training** develops task-specific skills in parallel. We combine them into a [single skill library](./docs/skills.md).

We transfer DexHarness from DexBench to HandsOn and a real-world robot without further training.

See our [blog post](https://krafton.ai/blog/dexharness/) and [technical report][paper] for details.

## Quickstart

Run from the repository root. Only scored episodes require an NVIDIA GPU, simulator assets, and a model account.

### DexBench · Conveyor picking (L1)

**Step 1. Prepare** · Use Python 3.12, set `DEXBENCH_ROOT`, and download the evaluation data, scene index and shared views. [DexBench setup guide](./docs/dexbench.md)

**Step 2. Check** · Verify the L1 inputs without launching the simulator.

```bash
python3 benchmarks/dexbench/run.py \
  --task l1 --dry-run
```

**Step 3. Run one episode** · [Build the Docker image and sign in](./docs/dexbench.md#3-run-a-scored-episode). Accept the NVIDIA terms before running.

```bash
ACCEPT_EULA=Y python3 \
  benchmarks/dexbench/run.py --task l1
```

### HandsOn · Pass Block (T21)

**Step 1. Prepare** · Patch the checkout at `HANDSON_ROOT`. Use Python 3.11 for the simulator and set `HOST_PYTHON` to Python 3.12. [HandsOn setup guide](./docs/handson.md)

**Step 2. Check** · Test the connection with synthetic observations.

```bash
python benchmarks/handson/run.py \
  --task T21 --dry-run \
  --host-python "$HOST_PYTHON"
```

**Step 3. Run one episode** · [Configure the model and sign in](./docs/handson.md#run-an-episode).

```bash
python benchmarks/handson/run.py \
  --task T21 \
  --host-python "$HOST_PYTHON"
```

For other tasks, use `--list` in place of `--task <id>`.

## Code overview

Both benchmarks share the [decision loop](./dexharness/turns.py), [tools](./dexharness/server.py), and [15 skills](./docs/skills.md). Each has its own robot adapter.

```text
dexharness/            Shared harness
├── prompt_rules.md    Shared instructions
├── skills/            Skill library
└── robot_side/        DexBench policy
benchmarks/
├── dexbench/
│   ├── run.py         DexBench launcher
│   └── v1.0/          Task Instruction
└── handson/
    ├── run.py         HandsOn launcher
    ├── handson_robot/ Robot adapter
    └── patches/       Simulator patch
docs/                  Setup guides
settings.example.json  Configuration
```

The real-world robot controller is not included.

<details>
<summary>Verify the installation</summary>

From the repository root, use Python 3.12 to check the skill library, task mapping, and 12 bundled DexBench task instructions.

```bash
python3 scripts/check_inputs.py
```

Add `--dexbench "$DEXBENCH_ROOT"` to check the three upstream task instructions, scene index and views, or `--handson "$HANDSON_ROOT"` to verify the patched simulator and robot files.

Copy [settings.example.json](./settings.example.json) to `settings.json` before signing in. Both launchers require a ChatGPT account with permission to use the selected model through the app. An OpenAI Platform API key alone cannot start a scored run. Keep settings, credentials and traces private. See [security and sign-in](./docs/security.md).

</details>

## Citation

```bibtex
@misc{jeon2026dexharness,
  title  = {{DexHarness}: Harness Learning for Dexterous Manipulation},
  author = {Jeon, Dongjae and Kim, Hyunseung and Lee, Kangwook},
  year   = {2026},
  month  = dec,
  eprint = {2612.42300},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url    = {https://arxiv.org/abs/2612.42300}
}
```

## License

Copyright 2026 KRAFTON AI. DexHarness is released under the [Apache License 2.0](./LICENSE). It builds on Astranomy, DexBench, HandsOn and other open-source work. See [third-party notices](./NOTICE.md) for credits and licenses, including those for the scenes in the demo video and figures.

[paper]: https://arxiv.org/abs/2612.42300
