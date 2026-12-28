# SPDX-FileCopyrightText: Copyright 2026 KRAFTON AI
# SPDX-FileCopyrightText: Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified by the DexHarness authors. Parts are adapted from RLWRLD/DexBench
# source/dexbench_arena/dexbench_arena_vlm_agent/policy.py. See NOTICE.md.

"""DexBench v1.0 beside the simulator: the robot, its cameras, its action space, what happened. DexBench's own IK, bounds, hand model,
state and cameras are used unchanged. What the model is told and when it is asked is the harness's business (`client`, mounted at /harness).
No object pose, depth, segmentation, success signal, row number or reset is given to the model.
"""
from __future__ import annotations

import functools
import base64, io, json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import ValidationError

import client as harness
from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase
from dexbench_arena.embodiments.joint_state import as_torch
from dexbench_arena_vlm_agent import adapters as X
from dexbench_arena_vlm_agent.policy import TASK_RECIPES, VlmGoalPolicy, VlmGoalPolicyCfg
from dexbench_arena_vlm_agent.upstream.action_adapter import InvalidAgentResponse
from dexbench_arena.evaluation.evaluation_signature import stamp_policy_settings


def shown_limits(args, limits):
    """The prompt gives the joint limits rounded to four digits, so a value at a rounded limit can lie just outside the real one.
    A value between the two is taken as the real limit. DexBench refuses everything farther out."""
    out = dict(args)
    for k, (lo, hi) in limits.items():
        v = out.get(k); lo, hi = float(lo), float(hi)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = lo if float(X._fmt(lo)) <= v < lo else hi if hi < v <= float(X._fmt(hi)) else v
    return out


def _t(x):
    return as_torch(x).detach().cpu().numpy().astype(np.float64)


def _R(q):  # x, y, z, w
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@functools.lru_cache(maxsize=1)
def _camera_design():
    """Every camera as DexBench designed it, from its published constants and asset only, never from the
    running scene: {observation key: (parent link of the robot model, the fixed 4x4 transform from that link to the camera's optical frame
    (ROS: +x image right, +y image down, +z forward), the lens as normalized intrinsics)}. The rigs are the ones DexBench builds its cameras
    from (RBY1_WUJI2_HEAD_RIG: ZED Mini on link_head_2, the right eye from the baseline; PALM_CAMERA_RIGS: on each wrist attachment), the lens
    the rig's calibrated model. A palm camera hangs under the asset's wrist attachment Xform `link_<side>_arm_6/wrist_camera`, which the robot
    model does not have: its fixed transform from link_<side>_arm_6 is read from the published robot asset file (RBY1_WUJI2_USD_PATH)."""
    from pxr import Usd, UsdGeom
    from dexbench_arena.embodiments.rby1_wuji2.constants import RBY1_WUJI2_USD_PATH
    from dexbench_arena.embodiments.rby1_wuji2.rby1_wuji2 import RBY1_WUJI2_HEAD_RIG
    from dexbench_arena.embodiments.rby1_wuji2.wrist_cameras import PALM_CAMERA_RIGS
    stage, out = None, {}
    for rig in (RBY1_WUJI2_HEAD_RIG, *PALM_CAMERA_RIGS):
        m = rig.calibrated_model()
        lens = {"fx": round(m.fx / m.width, 5), "fy": round(m.fy / m.height, 5), "cx": round(m.cx / m.width, 5), "cy": round(m.cy / m.height, 5)}
        for mount in rig.mounts():
            assert mount.convention == "ros", mount
            link, _, attach = mount.parent_link.partition("/"); attach_T = np.eye(4)
            if attach:
                stage = stage or Usd.Stage.Open(str(RBY1_WUJI2_USD_PATH))
                prims = [p for p in stage.Traverse() if str(p.GetPath()).endswith(f"/{link}/{attach}")]
                assert len(prims) == 1, (mount.parent_link, [str(p.GetPath()) for p in prims])
                attach_T = np.array(UsdGeom.Xformable(prims[0]).GetLocalTransformation(), dtype=np.float64).T  # USD row vectors -> column form
            optical = np.eye(4); optical[:3, :3] = _R(np.array(mount.rot, dtype=np.float64)); optical[:3, 3] = mount.pos
            out[f"{mount.obs_key}_rgb"] = (link, attach_T @ optical, lens)
    return out


@dataclass
class HarnessPolicyCfg(VlmGoalPolicyCfg):
    api: str = "chat"
    """Only so the parent builds no paid client; that client is never called."""
    api_key_env: str = ""
    server_url: str = ""
    token_file: str = "/run/harness_token"
    run_name: str = "run"
    recipe_file: str = ""
    """A task text used instead of the packaged recipe; empty uses DexBench's own."""
    fingertips: bool = False
    """Option: the hands take fingertip targets solved by finger IK (`fingertips.py`) besides DexBench's grasp values. Not DexBench's interface."""
    eef: bool = False
    """Option: end effectors for arms and hands (`eef.py`): the fingertip option, a palm target, the arm solved
    to convergence and the fingers re-solved from the measured hand at every control step. Not DexBench's interface."""
    no_grasp: bool = False
    """Option with eef: no `<hand>_grasp` and `<hand>_grasp_<finger>` among the goal's fields, so
    the fingers move by fingertip targets only. The closures stay in the measured state."""


@register_policy
class HarnessPolicy(VlmGoalPolicy, PolicyBase[HarnessPolicyCfg]):
    name = "robot_harness"
    hz = 30

    def __init__(self, config: HarnessPolicyCfg):
        tips = bool(config.fingertips) or bool(config.eef)
        super().__init__(config)  # builds DexBench's own adapter, replaced below
        if tips:
            from robot_harness_dexbench.fingertips import FingertipGoalAdapter
            from robot_harness_dexbench.eef import EefGoalAdapter
            a = (EefGoalAdapter if config.eef else FingertipGoalAdapter)(max_steps=1, ik_profile=config.ik_profile, linear_speed=config.max_linear_speed, angular_speed_deg=config.max_angular_speed_deg,
                                     joint_speed=config.max_joint_speed, grasp_s=config.grasp_s, reference_frame=config.eef_reference_frame, controller=config.eef_controller)
            self.action_adapter = a; self.observation_adapter._action_adapter = a
        self._pad_forces = bool(getattr(harness, "PAD_FORCES", False))
        self._begin(harness.Client(config.server_url, Path(config.token_file).read_text().strip(), config.max_attempts))

    def _begin(self, client):
        self.client, self.episode = client, 0
        self._plan, self._last, self._step, self._seg = None, None, 0, None
        self._watch, self._stops, self._prev_action = None, [], None  # what a "no" goal watches, every stop of the turn, the last action sent

    # ---- what the harness asks of a benchmark
    @property
    def run_name(self): return self.config.run_name

    @property
    def task(self): return self.task_description

    def texts(self):
        c = self.config
        return {"recipe": (Path(c.recipe_file) if c.recipe_file else TASK_RECIPES / f"{c.task_recipe}.txt").read_text().strip()}

    def _no_grasp(self): return bool(self.config.no_grasp) and bool(getattr(self.action_adapter, "eef_mode", False))
    def _shown(self, k): return not (self._no_grasp() and k.startswith(tuple(f"{s}_grasp" for s in X.HANDS)))

    def action_properties(self):
        schema = self.action_adapter.response_model.model_json_schema()
        return {k: ({"type": "string", **({"enum": [e for s in v.get("anyOf", []) for e in s.get("enum", [])]} if any("enum" in s for s in v.get("anyOf", [])) else {})}
                    if k == "note" or any(s.get("type") == "string" or "enum" in s for s in v.get("anyOf", [])) else {"type": "number"})
                for k, v in schema["properties"].items() if self._shown(k)}

    def fields(self): return {k for k in self.action_adapter.response_model.model_fields if self._shown(k)}

    def decode(self, args, state):
        a = self.action_adapter; args = shown_limits(args, dict(zip(X.BODY_JOINT_NAMES, a._limits[a._body_ids]))) if isinstance(args, dict) else args
        try:
            return np.asarray(a.decode_command(a.response_model.model_validate(args), state), dtype=np.float64)
        except (InvalidAgentResponse, ValidationError) as e:
            raise harness.Rejected(str(e)) from None

    def hold(self, state): return self.action_adapter.hold_goal(state)

    def cameras(self): return self._cameras(*self._now)

    def feedback(self, state): return self._feedback(state)

    def log(self, rec):
        with open(self.log_dir / "decisions.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ---- the simulator side
    def _bind(self, env) -> None:
        assert self.action_adapter.is_robot_action_space_supported(env), "needs the one-env RBY1-Wuji joint embodiment the frozen rows record"
        self.client.describe(self)
        self.config.system_prompt = self.client.instructions
        (self.log_dir / "system_prompt.txt").write_text(self.client.instructions + "\n")
        stamp_policy_settings(env.unwrapped, self.policy_settings())
        self._bound = True

    def policy_settings(self):
        return {**super().policy_settings(), "policy": self.name, "harness_version": harness.NAME, "skills_sha256": harness.SKILLS.manifest_sha256, "max_steps": harness.MAX_STEPS, "max_decisions": harness.MAX_DECISIONS,
                "cameras": "head stereo + palms", "geometry": True, "motion_feedback": True, "fingertips": bool(self.config.fingertips), "eef": bool(self.config.eef),
                **({"pad_forces": True} if self._pad_forces else {})}

    def _cameras(self, env, observation):
        """Each camera's calibration in the hands' reference frame, from the robot's measured joints (proprioception, through DexBench's own
        robot model, the one its IK uses) and DexBench's published camera design (`_camera_design`); nothing of the running scene is read but the
        images."""
        a = self.action_adapter; kin = a._kinematics; kin.update(a._joint_pos()[a._pink_order])
        frame = lambda name: np.asarray(kin.get_transform_frame_to_world(name).homogeneous, dtype=np.float64)
        to_ref = np.linalg.inv(frame(X.TORSO_FRAME_LINK if self.config.eef_reference_frame == "torso" else "base")); design = _camera_design()
        cams, imgs, brightest = {}, [], 0
        for key in sorted(observation["camera_obs"], key=lambda k: ("pov" not in k, "right" in k)):
            if key not in design:
                raise RuntimeError(f"camera {key} is not in DexBench's published camera design {sorted(design)}")
            link, mount, lens = design[key]; P = to_ref @ frame(link) @ mount
            n = key.replace("robot_pov_left_cam_rgb", "head_left").replace("robot_pov_right_cam_rgb", "head_right").replace("wrist_left_cam_rgb", "palm_left").replace("wrist_right_cam_rgb", "palm_right")
            cams[n] = {"t": P[:3, 3].round(4).tolist(), "R": P[:3, :3].round(5).tolist(), **lens}
            px = observation["camera_obs"][key][0].detach().cpu().numpy()[..., :3]; brightest = max(brightest, int(px.max()))
            b = io.BytesIO(); Image.fromarray(px).save(b, format="JPEG", quality=85)
            imgs.append([n, base64.b64encode(b.getvalue()).decode()])
        if brightest <= 2:  # Reject blank camera frames.
            print("[harness] NO PICTURES: all cameras are black", flush=True); raise RuntimeError("no pictures: all cameras are black")
        return cams, imgs

    def _feedback(self, state):
        if self._last is None:
            return None
        goal, steps, asked = self._last; n = 6 + len(self.action_adapter._suffixes)
        out = {"held_steps": min(steps, self._plan["done"]) if self._plan else steps}
        if self._stops:  # one entry per stopped hand
            out["stopped_early"] = self._stops
        for i, side in enumerate(X.HANDS):
            p = goal[i * n:i * n + 3]; m = np.array([state[f"{side}_{k}"] for k in "xyz"])
            out[side] = {"commanded_xyz": [round(float(v), 4) for v in p], "measured_xyz": [round(float(v), 4) for v in m], "error_m": round(float(np.linalg.norm(p - m)), 4)}
            want = self.action_adapter._closures(goal[i * n + 6:(i + 1) * n], self.action_adapter._shape[side])
            out[side]["closure_commanded_vs_measured"] = {f: [round(float(w), 2), state[f"{side}_grasp_{f}"]] for f, w in zip(X.FINGERS, want)}
        if getattr(self.action_adapter, "eef_mode", False):
            for side, d in self.action_adapter.feedback().items():
                out[side].update(d)
        elif getattr(self.action_adapter, "tip_mode", False):
            for side, tips in self.action_adapter.feedback().items():
                out[side]["fingertips"] = tips
        return out

    def _flush(self, state=None):
        """Writes the finished segment: every control step of it, and what it did, beside the turn that asked for it."""
        if self._seg is not None and self.client.started:
            self.client.post("/result", {"accepted": True, **self._seg, "step_end": self._step, "executed_steps": self._step - self._seg["step_start"],
                                         "state_after": state, "motion_feedback": self._feedback(state) if state else None})
        self._seg = None

    def get_action(self, env, observation):
        action = super().get_action(env, observation)
        self._prev_action = action[0].detach().cpu().numpy().astype(float)  # its arm columns are the joint targets the next step's arm is held to
        u = env.unwrapped; d = u.scene["robot"].data
        row = ({"step": self._step, "turn": self.client.turn, "action": [round(float(v), 5) for v in action[0].detach().cpu().numpy()],
                           "joint_pos": [round(float(v), 5) for v in _t(d.joint_pos)[0]], "time_left_s": self.action_adapter._time_left_s()})
        with open(self.log_dir / f"steps_ep{self.episode:03d}.jsonl", "a") as f:  # at once: a crash loses nothing
            f.write(json.dumps(row) + "\n")
        if self._step == 0:
            (self.log_dir / f"joint_names_ep{self.episode:03d}.json").write_text(json.dumps({"joint_pos": list(d.joint_names), "action": "the environment's own joint_pos action order"}))
        self._step += 1
        return action

    @staticmethod
    def _pad_force(observation):
        """DexBench's own policy observation term `fingertip_contact_force`: the normal contact force on each fingertip pad body (`<side>_<finger>_tip_sensor_frame`) in
        newtons, ordered left thumb to pinky, then right. Nothing else of the observation is read. None when the simulation has no pad sensor (DexBench drops it
        with deformable objects)."""
        try:
            force = observation["policy"]["fingertip_contact_force"]
        except (KeyError, TypeError):
            return None
        if force is None:
            return None
        v = _t(force)[0]
        assert v.shape == (len(X.HANDS) * len(X.FINGERS),), f"fingertip_contact_force has shape {v.shape}"
        return {s: {f: round(float(v[i * len(X.FINGERS) + j]), 4) for j, f in enumerate(X.FINGERS)} for i, s in enumerate(X.HANDS)}

    def _get_command(self, env, observation, env_id, state):
        if self._pad_forces:  # in the state the harness reads at every decision and in the record of every segment
            state["pad_force_N"] = self._pad_force(observation)
        if self._watch is not None and self._plan is not None and self._plan["done"] < self._plan["steps"]:
            self._check_touch(env, state)
        if self._plan is None or self._plan["done"] >= self._plan["steps"]:
            self._flush(state)
            self._now = (env, observation)
            goal, steps, args = self.client.decide(self, state)
            self._plan = {"goal": goal, "steps": steps, "done": 0}; self._last = (goal, steps, args)
            pads = state.get("pad_force_N") if self._pad_forces else None; self._stops = []
            no = [s for s in ("left", "right") if (args.get("expect_touch") or {}).get(s) == "no"]  # the hands said to touch nothing new
            self._watch = {"free": [(s, f) for s in no for f in X.FINGERS if pads and pads[s][f] <= 0], "arms": no} if no else None
            self._seg = {"turn": self.client.turn, "step_start": self._step, "asked_steps": min(steps, 10 ** 6), "note": args.get("note")}
        command = np.asarray(self.action_adapter.compute_command(self._plan["goal"], state), dtype=np.float32)
        self._plan["done"] += 1
        return self._hands_in_action_order(command)

    def _check_touch(self, env, state):
        """For each hand the model marked expect_touch "no", the goal stops at the first new touch of that hand it can sense, from official
        observations only: one of its fingertip pads that read 0 when the goal began now reads over STOP_PAD_N, or (from the goal's 4th step) a joint
        of its arm lags the target the last action sent it by STOP_ARM_RAD or more.
        Only the hand that touched stops, at its measured pose with its finger joint
        targets where they are (a finger pressing keeps pressing), and the torso and head stop too (`_freeze`). The other hand goes on with its goal
        while it still has a way to go; when no hand has, all stay STOP_HOLD steps and the turn ends."""
        done, hits = self._plan["done"], {}; pads = state.get("pad_force_N") if self._pad_forces else None
        if pads:
            for s, f in self._watch["free"]:
                v = pads[s][f]
                if v > harness.STOP_PAD_N and (s not in hits or v > hits[s][1]):
                    hits[s] = (f"{s}_{f} pad {v:.2f} N (it read 0 when the goal began)", v)
        if done >= 3 and self._prev_action is not None:
            d = env.unwrapped.scene["robot"].data; names = list(d.joint_names); q = _t(d.joint_pos)[0]
            for i, s in enumerate(("left", "right")):
                if s in hits or s not in self._watch["arms"]:
                    continue
                lag = max(abs(float(self._prev_action[7 * i + k]) - float(q[names.index(f"{s}_arm_{k}")])) for k in range(7))  # action columns: left arm 0-6, right arm 7-13
                if lag >= harness.STOP_ARM_RAD:
                    hits[s] = (f"{s} arm held back: a joint {lag:.2f} rad behind its command", lag)
        if not hits:
            return
        for s in sorted(hits):
            self._stops.append({"hand": s, "at_step": done, "of_steps": self._plan["steps"], "why": hits[s][0]})
            print(f"[harness] {s} hand stopped early at step {done}: {hits[s][0]}", flush=True)
        self._watch = {"free": [(s, f) for s, f in self._watch["free"] if s not in hits], "arms": [s for s in self._watch["arms"] if s not in hits]}
        if not self._watch["free"] and not self._watch["arms"]:
            self._watch = None
        self._plan["goal"] = self._freeze(set(hits), state)
        if not any(self._moving(s) for s in X.HANDS if s not in self.action_adapter._frozen):
            self._plan["steps"] = min(self._plan["steps"], done + harness.STOP_HOLD)
        for e in self._stops:
            e["then_held_steps"] = harness.STOP_HOLD if self._plan["steps"] == done + harness.STOP_HOLD else None

    def _freeze(self, sides, state):
        """The goal with the stopped hands where they are measured now (grasp point and angles), their 20 finger joint targets and the body's
        joint targets where the adapter's ramp has them now; the stopped hands' setpoints jump to the measured pose, so nothing leads them on. The adapter keeps these as the hands' and the body's last targets for the next goal."""
        a = self.action_adapter; n, pc, nb = 6 + len(a._suffixes), 7 + len(a._suffixes), len(X.BODY_JOINT_NAMES)
        goal = np.array(self._plan["goal"], dtype=np.float64); last = a._last; poses = a._grasp_poses()
        for i, s in enumerate(X.HANDS):
            if s not in sides:
                continue
            goal[i * n:i * n + 6] = [float(state[f"{s}_{k}"]) for k in X.EEF_AXES]
            if last is not None:
                goal[i * n + 6:(i + 1) * n] = last[i * pc + 7:(i + 1) * pc]
                p, q = poses[s]; last[i * pc:i * pc + 3] = p[0].cpu().numpy(); last[i * pc + 3:i * pc + 7] = q[0].cpu().numpy()  # Restart the setpoint at the measured pose of the stopped hand.
            a.freeze(s, goal[i * n:i * n + 6], goal[i * n + 6:(i + 1) * n])
        if last is not None:
            goal[-nb:] = last[2 * pc:]; a.freeze_body(goal[-nb:])
        return goal

    def _moving(self, s):
        """Whether hand s's setpoint has still a way to go to this goal (position, angle or finger joints)."""
        a = self.action_adapter; last = a._last
        if last is None:
            return True
        n, pc, i = 6 + len(a._suffixes), 7 + len(a._suffixes), X.HANDS.index(s); g = self._plan["goal"]
        from robot_harness_dexbench.eef import angle_deg
        return bool(np.linalg.norm(np.asarray(g[i * n:i * n + 3]) - last[i * pc:i * pc + 3]) > 1e-3
                    or angle_deg(a._rot(last[i * pc + 3:i * pc + 7]), X._matrix(s, *g[i * n + 3:i * n + 6])) > 0.5
                    or np.max(np.abs(np.asarray(g[i * n + 6:(i + 1) * n]) - last[i * pc + 7:(i + 1) * pc])) > 1e-3)

    def _hands_in_action_order(self, command):
        """DexBench's `command_to_action` hands over the left hand's 20 joints and then the right hand's 20, but the robot's action lists them joint row by
        joint row (five left fingers, five right fingers, then the next row). This puts the 40 values in the action's own order."""
        a = self.action_adapter; n = 7 + len(a._suffixes); slots = np.r_[7:n, n + 7:2 * n]; given = [f"{s}_{x}" for s in X.HANDS for x in a._suffixes]
        out = command.copy(); out[slots] = command[slots][[given.index(j) for j in X.RBY1_WUJI2_HAND_JOINT_ACTION_NAMES]]
        return out

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if self.client.started:
            try:
                self._flush()
                self.client.post("/close", {})
            except Exception as e:  # the next /start closes it anyway
                print("[harness] close:", e, flush=True)
            self.episode += 1
        self.client.new_episode()
        self._plan, self._last, self._step, self._seg = None, None, 0, None
        self._watch, self._stops, self._prev_action = None, [], None  # what a "no" goal watches, every stop of the turn, the last action sent
