# Skill library

Each Markdown file contains the guidance returned by `read_skill`. The model selects a name from the same [index](../dexharness/skills/index.md) across tasks.

| Skill | Use |
| --- | --- |
| [`drive_bolts`](../dexharness/skills/drive_bolts.md) | Fasten two bolts with a power driver. |
| [`insert_drawer`](../dexharness/skills/insert_drawer.md) | Insert a detergent drawer into a washing machine. |
| [`kit_moving_box`](../dexharness/skills/kit_moving_box.md) | Place a part into a kit box on a moving conveyor. |
| [`orient_parcels`](../dexharness/skills/orient_parcels.md) | Turn parcels barcode-up and place them on a conveyor. |
| [`pack_invoice`](../dexharness/skills/pack_invoice.md) | Pick the top invoice sheet from a stack and put it in a carton. |
| [`pick_conveyor_bags`](../dexharness/skills/pick_conveyor_bags.md) | Pick polybags off a moving conveyor and place them in a tote. |
| [`pick_fruit`](../dexharness/skills/pick_fruit.md) | Pick one specified fruit from a produce display. |
| [`plug_connector`](../dexharness/skills/plug_connector.md) | Insert a wiring harness connector into its socket. |
| [`pour_water`](../dexharness/skills/pour_water.md) | Pour water from a jug into a wine glass. |
| [`retrieve_drink`](../dexharness/skills/retrieve_drink.md) | Retrieve a specified drink from a packed refrigerator. |
| [`separate_utensil`](../dexharness/skills/separate_utensil.md) | Remove one utensil from a held bundle and place it in the requested location. |
| [`shelve_carton`](../dexharness/skills/shelve_carton.md) | Place a carton in a shelf slot. |
| [`stack_dishes`](../dexharness/skills/stack_dishes.md) | Move a stack of dishes from a table as one stack. |
| [`thread_leveling_leg`](../dexharness/skills/thread_leveling_leg.md) | Thread a leveling leg into a cabinet by hand. |
| [`unload_parcel`](../dexharness/skills/unload_parcel.md) | Move a parcel from a cage to a conveyor. |

## How the robot pours water into a glass

The [water pouring task](../benchmarks/dexbench/v1.0/recipes/db_h2.txt) asks the robot to pour water into a wine glass. A stream can look centered in one camera and skim the rim in another. The [skill](../dexharness/skills/pour_water.md) tells the model what to check at each step.

1. **Locate the handle.** Mark the same point in the head and palm views. Call `triangulate` to estimate its 3D position.
2. **Test the grip.** Use `plan_hand` to align the fingers and `execute_goal` to move. Lift slightly and check whether the bottom of the jug swings away.
3. **Correct the pour.** Use `crop` to inspect the stream in both views. If it drifts toward the rim, let the flow subside. Then shift the jug toward the center before tilting further.

## How the model selects and remembers skills

Both simulators share the [skill index](../dexharness/skills/index.md) and the same [lookup instruction](../dexharness/skill_library.py).

> Before acting, review the available skills. If a skill matches the current task, call `read_skill(name)` to read its guidance before planning your first action. If no skill matches, read all the skills instead.

Reading a skill advances no simulation steps. When the conversation is compacted, the harness restores the first successful lookup and full result for each distinct skill read in that episode. See [episode memory and tool limits](../dexharness/README.md).

## Explore a skill without a simulator

Run this from the repository root with Python 3.12. The example uses only the standard library and needs no simulator, GPU, or model access.

```bash
python3 -B - <<'PY'
from pathlib import Path
import sys

root = Path("dexharness")
sys.path.insert(0, str(root.resolve()))
from skill_library import SkillLibrary

library = SkillLibrary(root / "skills")
print(library.read("pour_water"))
PY
```

The output starts with **Reach past the handle**. You are reading the same [pouring skill](../dexharness/skills/pour_water.md) the model receives when it calls `read_skill("pour_water")`.
