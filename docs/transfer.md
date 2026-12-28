# Try DexHarness on your benchmark

**Start with a working example.** Follow the [DexBench](dexbench.md) or [HandsOn](handson.md) setup guide. Run the dry check first, then try one scored episode with your model.

## Connect a new simulator

DexHarness ships with two simulator adapters. For a third benchmark, reuse the [decision loop](../dexharness/turns.py) and [skill library](skills.md). The HandsOn port shows how to adapt the robot interface.

1. **Map observations.** Start with [policy.py](../benchmarks/handson/handson_robot/policy.py). Supply the task instruction, camera views, measured robot state, and available sensor feedback. Describe the robot's controls and coordinate frames in [prompt_common.md](../benchmarks/handson/interface/prompt_common.md).
2. **Translate actions.** Use [adapter.py](../benchmarks/handson/handson_robot/adapter.py) to see how wrist and fingertip targets become simulator commands. Match the joint order, units, limits, and control rate to your robot.
3. **Calibrate the tools.** [host.py](../benchmarks/handson/handson_robot/host.py) loads the shared harness and installs [robot-specific calculations](../benchmarks/handson/handson_robot/calculators.py). Check camera projections against visible landmarks and compare a planned hand pose with the measured pose after a short motion.
4. **Verify one episode.** Test the adapter with a recorded observation, then run a short scripted motion in simulation. Check the feedback before connecting the model. Use your benchmark's own evaluator to score the episode.

For a transfer evaluation, keep the shared instructions and skills fixed. Document any changes to the robot interface and observation space.
