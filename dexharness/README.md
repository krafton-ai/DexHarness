# DexHarness

This harness includes a shared library of 15 DexBench skills.

## What the model receives

Every task gets the same [skill index](skills/index.md) and the following instruction after the shared instructions and the task instruction.

> Before acting, review the available skills. If a skill matches the current task, call `read_skill(name)` to read its guidance before planning your first action. If no skill matches, read all the skills instead.

The model chooses a name. Only a successful tool call returns the corresponding Markdown body. The server accepts any listed name independent of the task. The model can proceed without a lookup. A lookup consumes an analysis call and may add a model request within the turn. It advances no simulation steps.

After each compaction, the model receives the task and summary, then the first successful `read_skill` call and full result for each distinct skill read in this episode, followed by the recent observations. The harness preserves the original call IDs, roles, text and order of first use. Repeated reads of the same skill add no extra copies to the restored context. Failed reads add nothing. The harness also keeps these pairs in a shortened summary request after context overflow.

`read_skill` counts toward the 16 memory and calculator calls allowed per turn (`MAX_MEMORY_CALLS_PER_TURN`). Reading all 15 skills on one turn leaves 1 call for the other tools on that turn. A new episode starts with no retained skill. `turns.jsonl` records every tool call.
