"""Use the shared DexHarness client with HandsOn geometry and world-frame feedback."""
import importlib.util
import json
import sys
from pathlib import Path

from handson_robot.geometry import geometry_text
from handson_robot.host import CORE

HERE = Path(__file__).resolve().parent


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(CORE))
original = _module("dexharness_client", CORE / "client.py")

NAME = original.NAME
MAX_DECISIONS = original.MAX_DECISIONS
STOP_PAD_N, STOP_HOLD = original.STOP_PAD_N, original.STOP_HOLD
STOP_ARM_RAD = json.loads((HERE / "handson.json").read_text())["stop_arm_rad"]
PAD_FORCES = True
Rejected = original.Rejected
support = original.decision_support
SKILLS = original.SKILLS


def world_support(*args, **kwargs):
    result = support(*args, **kwargs)
    if "hand_axes_torso" in result:
        result["hand_axes_world"] = result.pop("hand_axes_torso")
    return result


original.decision_support = world_support


class Client(original.Client):
    _planning = None

    def decide(self, b, state):
        self._planning = b.adapter.arm_planning_state(b.arm_assigned)
        try:
            return super().decide(b, state)
        finally:
            self._planning = None

    def post(self, path, body):
        # Episode.act keeps state in calculator memory. Only text and images go to
        # the model. Retried decisions reuse that same observation on the host.
        if path == "/act" and "state" in body and self._planning is not None:
            body = {**body, "state": {**body["state"], "_arm_planning": self._planning}}
        return super().post(path, body)

    def describe(self, b):
        super().describe(b)
        common = (HERE / "prompt_common.md").read_text().strip()
        profile = "pad_only" if b.profile == "extended" and not b.arm_lag_stop else b.profile
        feedback = (HERE / f"feedback_{profile}.md").read_text().strip()
        common = common.replace("{{GEOMETRY}}", geometry_text()).replace("{{FEEDBACK}}", feedback)
        shared = (common + "\n\n" + original.PROMPT_RULES + "\n\n" + b.texts()["recipe"]).strip()
        self.instructions = SKILLS.instructions(shared)
