# Third-party notices

Copyright 2026 KRAFTON AI. DexHarness is licensed under the [Apache License 2.0](LICENSE). It includes or adapts the work below.

## Code

- **[Astranomy](https://research.nvidia.com/labs/srl/projects/astranomy/) and [RoboLab](https://github.com/NVlabs/RoboLab)** (NVIDIA, Apache-2.0). Harness training started from a simplified version of the Astranomy agentic harness. `dexharness/archive.py` adapts its episode archive and memory tools for the Responses API. `dexharness/turns.py` and `dexharness/server.py` reuse some of its tool-call checks and messages. See the [license](dexharness/LICENSE-RoboLab).
- **[DexBench](https://github.com/RLWRLD/DexBench)** (Copyright (c) 2026, RLWRLD Inc. and contributors, Apache-2.0). `dexharness/robot_side/` extends its VLM policy and end-effector adapter. `benchmarks/handson/handson_robot/` ports that adapter's control logic and fixed grasp to HandsOn. The instructions in `benchmarks/dexbench/v1.0/recipes/` describe its task definitions. The parts of its notice that apply to this code follow at the end of this file.
- **[Isaac Lab Arena](https://github.com/isaac-sim/IsaacLab-Arena)** (Copyright (c) 2026, The Isaac Lab Arena Project Developers, Apache-2.0). The DexBench policy and adapters build on its VLM policy.
- **[HandsOn](https://github.com/TsinghuaC3I/HandsOn)** (Copyright (c) 2026 HandsOn contributors, MIT). `benchmarks/handson/patches/handson.patch` modifies its evaluator and controllers. See the [license](benchmarks/handson/patches/LICENSE-HandsOn).
- **[OpenAI Codex](https://github.com/openai/codex)** (Copyright 2025 OpenAI, Apache-2.0). `dexharness/turns.py` uses its truncation marker.
- **[pi](https://github.com/earendil-works/pi)** (Copyright (c) 2026 Earendil Inc., MIT). `dexharness/signin.py` adapts its OAuth flow with a different app name, configuration directory and login commands. The license follows at the end of this file.

## Images and video

The demo video and figures in `assets/` show simulator scenes that we rendered and real-robot trials that we recorded. We cropped and edited both. The licenses of the original assets apply to the simulator scenes.

- **DexBench scenes** use the [DexBench assets](https://huggingface.co/datasets/RLWRLD/DexBench-assets/blob/4302f7312b1338f875c656eba583fafd19dbc495/ASSET_LIST.md), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) unless noted there. Providers are NdotLight, SpaceAI, LG Electronics, PhysicsSimLab, RLWRLD, NVIDIA, ForgeCAD and Palatial Platforms. Some scenes include Fab content, "Modern Convenience Store" by Nameless Worker, "Factory Environment Collection" by Denys Rutkovskyi and "Luxury French Dining Room | 12-Seater Hotel Banquet Hall" by LIU BIN.
- **HandsOn scenes** use assets from the HandsOn repository. Its [notice](https://github.com/TsinghuaC3I/HandsOn/blob/dcdd0f66f9de6221296d2eb650a3b14cd1f59490/NOTICE) and the license files next to each asset list their sources and terms. The blocks in T21 and T44, and the tools, bowl and other objects in T21, come from [Lightwheel-YCB](https://github.com/LightwheelAI/Lightwheel-YCB) by LightwheelAI, licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We rendered, cropped and edited these scenes. They are not covered by this repository's Apache-2.0 license and may not be used commercially.

Product names, logos and character artwork belong to their owners.

## DexBench notice

These excerpts come from the [DexBench NOTICE](https://github.com/RLWRLD/DexBench/blob/dd7630f87bf8ab34a16ee1ab12bf738836060ff8/NOTICE).

```
DexBench
Copyright (c) 2026, RLWRLD Inc. and contributors.

RLWRLD-authored source code, scripts, build recipes, configuration files and
text documentation in this repository are licensed under Apache-2.0, unless
a file or component states otherwise.

1. IsaacLab-Arena VLM policy, adapters and object-state getters (Apache-2.0)

   Copyright (c) 2026, The Isaac Lab Arena Project Developers.
   All rights reserved.
   Contributors: https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md
   Project: https://github.com/isaac-sim/IsaacLab-Arena
```

## pi license

```
MIT License

Copyright (c) 2026 Earendil Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
