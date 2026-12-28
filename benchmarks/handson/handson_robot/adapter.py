# SPDX-FileCopyrightText: Copyright 2026 KRAFTON AI
# SPDX-FileCopyrightText: Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified by the DexHarness authors. Parts are adapted from RLWRLD/DexBench
# source/dexbench_arena/dexbench_arena_vlm_agent/adapters.py. See NOTICE.md.

"""The harness's action space on HandsOn: DexBench's EefGoalAdapter + the fingertip option (fingertips.py) + eef.py, ported from Isaac Lab
tensors to plain numpy over HandsOn's EEF52 boundary. Same fields, bounds logic, speed limits, finger ramp, finger IK and eef re-solve;
torso and head are gone (the ROKAE arms are fixed in the world), and the reference frame is HandsOn's world.

Only the no_grasp setting is ported: a hand moves its fingers by pad targets, and the closures along the fixed grasp stay in the
measured state. A hand stopped early is frozen (freeze, _hold_*). Each goal gets one reach report, shared with plan_hand.

Pose convention per hand (DexBench's): grasp point x, y, z (m) and pitch_deg, roll_deg, yaw_deg from the straight-down hand, rotation
Rz(yaw) Rx(roll) Ry(pitch) R0. A setpoint's orientation is kept as a quaternion (x, y, z, w), as DexBench's command vector does.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import wuji1 as W
from .arm_planner import endpoint
from .wuji1 import FINGERS, HANDS, MARGIN_M, WORKSPACE

AXES = ("x", "y", "z")
EEF_AXES = ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg")
ANGLE_RANGES_DEG = {"pitch_deg": (-180.0, 180.0), "roll_deg": (-90.0, 90.0), "yaw_deg": (-180.0, 180.0)}  # DexBench's
NJ = 20
N = 6 + NJ      # goal per hand: grasp point, angles, 20 hand joints
PC = 7 + NJ     # setpoint per hand: grasp point, quaternion xyzw, 20 hand joints
ARRIVED_M, ARRIVED_DEG, SETTLED_M, CAP_M, FINGER_ITERS = 0.001, 0.5, 0.0005, 0.03, 25  # eef.py
STATE_SIDES = ("right", "left")  # EEF52 order


class InvalidAgentResponse(ValueError):
    """An answer that cannot be executed (DexBench's name); its text goes back to the model."""


def fmt(value):
    return f"{float(value):.4g}"


def matrix_from_turn(pitch_deg, roll_deg, yaw_deg):
    """Rz(yaw) @ Rx(roll) @ Ry(pitch) (DexBench _matrix_from_turn)."""
    return Rotation.from_euler("ZXY", [yaw_deg, roll_deg, pitch_deg], degrees=True).as_matrix()


def matrix(side, pitch_deg, roll_deg, yaw_deg):
    """(pitch, roll, yaw) -> palm_link rotation in the world."""
    return matrix_from_turn(pitch_deg, roll_deg, yaw_deg) @ W.R0


def euler_deg(side, R):
    """The inverse of matrix(), roll in [-90, 90] (DexBench _euler_deg)."""
    rel = np.asarray(R, float) @ W.R0.T
    roll = math.asin(max(-1.0, min(1.0, rel[2, 1])))
    if abs(math.cos(roll)) < 1e-6:
        return 0.0, math.degrees(roll), math.degrees(math.atan2(rel[1, 0], rel[0, 0]))
    return math.degrees(math.atan2(-rel[2, 0], rel[2, 2])), math.degrees(roll), math.degrees(math.atan2(-rel[0, 1], rel[1, 1]))


def angle_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0))))


def quat_xyzw(R): return Rotation.from_matrix(R).as_quat()
def rot(q): return Rotation.from_quat(np.asarray(q, float)).as_matrix()


def palm_from_grasp(side, R):
    """The palm centre minus the grasp point, for a hand whose palm_link rotation is R."""
    return R @ (W.PALM_LOCAL[side] - W.GRASP_LOCAL[side])


class Measured:
    """One step's measured robot, from EEF52's state (right26, left26: palm xyz, palm rotvec, 20 finger joints)."""

    def __init__(self, state52):
        s = np.asarray(state52, float).reshape(2, 26); self.palm_p, self.palm_R, self.hand = {}, {}, {}
        for i, side in enumerate(STATE_SIDES):
            self.palm_p[side] = s[i, :3].copy(); self.palm_R[side] = Rotation.from_rotvec(s[i, 3:6]).as_matrix(); self.hand[side] = s[i, 6:].copy()

    def grasp(self, side):
        return self.palm_p[side] + self.palm_R[side] @ W.GRASP_LOCAL[side]


class GoalAdapter:
    def __init__(self, *, linear_speed, angular_speed_deg, grasp_s, hz=30):
        self.linear_speed, self.angular_speed_deg, self.grasp_s, self.dt = linear_speed, angular_speed_deg, grasp_s, 1.0 / hz
        self.ik = W.IK
        self.suffixes = list(W.SUFFIXES)
        # DexBench's response model order with no_grasp's hidden grasp fields and no body joints: note, the poses, the pads (fingertips.py),
        # the palms (eef.py)
        self.fields = ["note"] + [f"{s}_{a}" for s in HANDS for a in EEF_AXES] + [f"{s}_{f}_{a}" for s in HANDS for f in FINGERS for a in AXES] \
            + [f"{s}_palm_{a}" for s in HANDS for a in AXES]
        self.hand_step = self.dt * W.EIGENGRASP_MAX / grasp_s
        self.reset()

    # ---- DexBench _RobotGoalAdapter / EefGoalAdapter / FingertipGoalAdapter / eef.EefGoalAdapter resets
    def reset(self):
        self._last = None; self.m = None
        self._hand_goal, self._pose_goal = {}, {}
        self._tips = {s: {} for s in HANDS}; self.report = {}
        self.arm_miss, self.tip_miss, self._was, self._latch = {}, {s: {} for s in HANDS}, {}, {}
        self._named, self._goal_no = {s: set() for s in HANDS}, 0
        self._frozen, self._hold_pose, self._hold_hand = set(), {}, {}
        self.arm_q = None  # measured arm joints when HandsOn sends them (EXT_HANDSON_ARM_JOINTS), for the reach check's first start

    def observe(self, state52, arm_q=None):
        self.m = Measured(state52); self.arm_q = arm_q

    # ---- the measured state the model reads (DexBench EefGoalAdapter.state + fingertips + eef)
    def grasp_poses(self):
        return {s: (self.m.grasp(s), self.m.palm_R[s]) for s in HANDS}

    def arm_planning_state(self, assigned=None):
        """Private inputs for the local HandsOn planner, separate from model observations."""
        if self.arm_q is None:
            return None
        out = {}
        for i, side in enumerate(HANDS):
            # The ramp continues from the previous setpoint even when the hand lags.
            if self._last is None:
                xyz, R = self.m.grasp(side), self.m.palm_R[side]
            else:
                c = i * PC
                xyz, R = self._last[c:c + 3], rot(self._last[c + 3:c + 7])
            out[side] = dict(q=self.arm_q[side].tolist(), xyz=xyz.tolist(), R=R.tolist(),
                             assigned=assigned[side] if assigned is not None else None)
        return out

    def measured_tips(self):
        out = {}
        for s in HANDS:
            local = self.ik.tips(s, self.m.hand[s]); p, R = self.m.palm_p[s], self.m.palm_R[s]
            out[s] = {f: {"xyz": (p + R @ v).round(4).tolist(), "local": v} for f, v in local.items()}
        return out

    def measured_palms(self):
        return {s: self.m.grasp(s) + palm_from_grasp(s, self.m.palm_R[s]) for s in HANDS}

    def state(self, time_left_s):
        state = {"time_left_s": time_left_s}
        for side, (point, R) in self.grasp_poses().items():
            state.update({f"{side}_{a}": round(float(v), 4) for a, v in zip("xyz", point)})
            state.update({f"{side}_{a}": round(v, 1) for a, v in zip(EEF_AXES[3:], euler_deg(side, R))})
            c = W.closures(side, self.m.hand[side])
            state[f"{side}_grasp"] = round(float(np.mean(c)), 2)
            state.update({f"{side}_grasp_{f}": round(float(v), 2) for f, v in zip(FINGERS, c)})
        for s, tips in self.measured_tips().items():
            state.update({f"{s}_{f}_tip": v["xyz"] for f, v in tips.items()})
        state.update({f"{s}_palm": p.round(4).tolist() for s, p in self.measured_palms().items()})
        return state

    # ---- goals
    def hold_goal(self, proprioception):
        return self.decode_command({"note": "hold"}, proprioception)

    def decode_command(self, response: dict, proprioception: dict) -> np.ndarray:
        r = dict(response)
        lo, hi = WORKSPACE
        for s in self._hold_pose:  # a hand stopped early continues from where it was held, not from its old goal
            self._pose_goal[s] = list(self._hold_pose[s]); self._hand_goal[s] = self._hold_hand[s].copy()
        # eef.py: a palm target becomes the grasp point of the same hand pose
        for s in HANDS:
            v = [r.get(f"{s}_palm_{a}") for a in AXES]
            if all(x is None for x in v):
                continue
            if any(x is None for x in v):
                raise InvalidAgentResponse(f"{s}_palm: give its x, y and z together")
            if any(r.get(f"{s}_{a}") is not None for a in AXES):
                raise InvalidAgentResponse(f"{s}: give the palm or the grasp point in one goal, not both")
            for a, x, l, h in zip(AXES, v, lo, hi):
                if not l - MARGIN_M <= x <= h + MARGIN_M:
                    raise InvalidAgentResponse(f"{s}_palm_{a}={x} is outside its bounds [{fmt(l - MARGIN_M)}, {fmt(h + MARGIN_M)}]")
            last = self._pose_goal.get(s) or [proprioception[f"{s}_{a}"] for a in EEF_AXES]
            ang = [r.get(f"{s}_{a}") if r.get(f"{s}_{a}") is not None else last[3 + i] for i, a in enumerate(EEF_AXES[3:])]
            g = np.array(v, dtype=float) - palm_from_grasp(s, matrix(s, *ang))
            r.update({f"{s}_{a}": float(g[i]) for i, a in enumerate(AXES)})
            for a in AXES:
                r.pop(f"{s}_palm_{a}", None)
        named = {s: {f for f in FINGERS if r.get(f"{s}_{f}_x") is not None} for s in HANDS}
        # fingertips.py: pad targets
        given = {s: {} for s in HANDS}
        for s in HANDS:
            for f in FINGERS:
                v = [r.get(f"{s}_{f}_{a}") for a in AXES]
                if any(x is None for x in v) and any(x is not None for x in v):
                    raise InvalidAgentResponse(f"{s}_{f}: give its x, y and z together")
                if v[0] is None:
                    continue
                for a, x, l, h in zip(AXES, v, lo, hi):
                    if not l - MARGIN_M <= x <= h + MARGIN_M:
                        raise InvalidAgentResponse(f"{s}_{f}_{a}={x} is outside its bounds [{fmt(l - MARGIN_M)}, {fmt(h + MARGIN_M)}]")
                given[s][f] = np.array(v, dtype=float)
        # DexBench EefGoalAdapter.decode_command (eef_abs, no grasp fields, no body joints)
        bounds = {f"{s}_{a}": (lo[i], hi[i]) for s in HANDS for i, a in enumerate(AXES)}
        bounds.update({f"{s}_{a}": rng for s in HANDS for a, rng in ANGLE_RANGES_DEG.items()})
        for name, (low, high) in bounds.items():
            value = r.get(name)
            if value is not None and float(fmt(low)) <= value < low:
                value = low; r[name] = value
            elif value is not None and high < value <= float(fmt(high)):
                value = high; r[name] = value
            if value is not None and not low <= value <= high:
                raise InvalidAgentResponse(f"{name}={value} is outside its bounds [{fmt(low)}, {fmt(high)}]")
        goal, poses = [], {}
        for s in HANDS:
            last = self._pose_goal.get(s) or [proprioception[f"{s}_{a}"] for a in EEF_AXES]
            poses[s] = [r.get(f"{s}_{a}") if r.get(f"{s}_{a}") is not None else last[i] for i, a in enumerate(EEF_AXES)]
            goal += poses[s]
            hand = self._hand_goal.get(s, self._commanded_hand(s))
            goal += list(hand)
        goal = np.array(goal, dtype=np.float64)
        self._pose_goal = poses
        # fingertips.py: solve the named pads from the goal's hand pose
        self.report = {}
        for i, s in enumerate(HANDS):
            if not given[s]:
                continue
            pose = goal[i * N:i * N + 6]; R = matrix(s, *pose[3:6]); palm0 = pose[:3] - R @ W.GRASP_LOCAL[s]
            hand = goal[i * N + 6:(i + 1) * N].copy(); self.report[s] = {}
            for f, t in given[s].items():
                local = R.T @ (t - palm0); self._tips[s][f] = local
                q4, miss = self.ik.solve(s, f, local, hand); hand[self.ik.cols[f]] = q4
                self.report[s][f] = round(miss, 4)
            goal[i * N + 6:(i + 1) * N] = hand; self._hand_goal[s] = hand
        self._goal_no += 1; self._named = named
        self._reach_check(goal)
        self._frozen, self._hold_pose, self._hold_hand = set(), {}, {}
        return goal

    def _commanded_hand(self, s):
        """The hand joints last commanded (the setpoint's), else as measured (DexBench reads the simulator's joint targets)."""
        if self._last is not None:
            i = HANDS.index(s); return np.array(self._last[i * PC + 7:(i + 1) * PC], float)
        return self.m.hand[s].copy()

    # ---- Contact-aware control
    def freeze(self, side, pose, hand):
        self._frozen.add(side); self._hold_pose[side] = [float(v) for v in pose]; self._hold_hand[side] = np.array(hand, dtype=float)

    def _reach_check(self, goal):
        for i, s in enumerate(HANDS):
            g = goal[i * N:i * N + 6]; R = matrix(s, *g[3:6]); p = np.asarray(g[:3], float) - R @ W.GRASP_LOCAL[s]
            self.arm_miss[s] = endpoint(s, p, R, None if self.arm_q is None else self.arm_q[s])

    # ---- every control step
    def compute_command(self, goal: np.ndarray) -> np.ndarray:
        goal = np.array(goal, dtype=np.float64)
        if any(self._tips.values()):  # eef.py: once arrived and settled, the named fingers are solved once more from the measured hand
            for i, s in enumerate(HANDS):
                if not self._tips[s] or s in self._frozen:
                    continue
                if self._last is not None:
                    c = i * PC; ps, Rs = np.asarray(self._last[c:c + 3], float), rot(self._last[c + 3:c + 7])
                else:
                    ps, Rs = np.asarray(goal[i * N:i * N + 3], float), matrix(s, *goal[i * N + 3:i * N + 6])
                gp, gR = np.asarray(goal[i * N:i * N + 3], float), matrix(s, *goal[i * N + 3:i * N + 6])
                pm, Rm = self.m.grasp(s), self.m.palm_R[s]
                arrived = np.linalg.norm(ps - gp) < ARRIVED_M and angle_deg(Rs, gR) < ARRIVED_DEG
                settled = s in self._was and np.linalg.norm(pm - self._was[s]) < SETTLED_M; self._was[s] = pm
                named = [f for f in self._tips[s] if f in self._named.get(s, ())]
                if not named:
                    continue
                key = self._goal_no; held = self._latch.get(s)
                if held is None or held[0] != key:
                    held = self._latch[s] = [key, None]; self.tip_miss[s] = {}
                if held[1] is None:
                    if not (arrived and settled):
                        continue
                    off = W.GRASP_LOCAL[s]; ws = ps - Rs @ off; wm = pm - Rm @ off
                    hand = np.array(goal[i * N + 6:(i + 1) * N], dtype=float)
                    for f in named:
                        local = self._tips[s][f]; d = Rm.T @ (ws + Rs @ local - wm) - local; k = float(np.linalg.norm(d)); d = d * min(1.0, CAP_M / k) if k > 0 else d
                        q4, miss = self.ik._solve(s, f, local + d, hand, iters=FINGER_ITERS)
                        hand[self.ik.cols[f]] = q4; self.tip_miss[s][f] = round(miss, 4)
                    held[1] = hand
                goal[i * N + 6:(i + 1) * N] = held[1]; self._hand_goal[s] = held[1].copy()
        # DexBench EefGoalAdapter.compute_command: one step from the last setpoint toward the goal
        if self._last is None:
            last = []
            for s in HANDS:
                last += [*self.m.grasp(s), *quat_xyzw(self.m.palm_R[s]), *self.m.hand[s]]
            self._last = np.array(last)
        command = self._last.copy()
        for i, s in enumerate(HANDS):
            g, c = i * N, i * PC
            delta = goal[g:g + 3] - command[c:c + 3]; distance = float(np.linalg.norm(delta))
            if distance > 0:
                command[c:c + 3] += delta * min(1.0, self.linear_speed * self.dt / distance)
            target = Rotation.from_matrix(matrix(s, *goal[g + 3:g + 6])); current = Rotation.from_quat(command[c + 3:c + 7])
            angle = math.degrees((current.inv() * target).magnitude())
            fraction = min(1.0, self.angular_speed_deg * self.dt / angle) if angle > 1e-6 else 1.0
            command[c + 3:c + 7] = Slerp([0.0, 1.0], Rotation.concatenate([current, target]))([fraction]).as_quat()[0]
            hand = command[c + 7:c + PC]
            command[c + 7:c + PC] = hand + np.clip(goal[g + 6:g + N] - hand, -self.hand_step, self.hand_step)
        self._last = command
        return command

    @staticmethod
    def to_eef52(command):
        """The setpoint as HandsOn's EEF52 action: per side (right, then left) palm_link position, rotation vector, 20 finger joints."""
        out = []
        for s in STATE_SIDES:
            c = HANDS.index(s) * PC; R = rot(command[c + 3:c + 7]); p = np.asarray(command[c:c + 3]) - R @ W.GRASP_LOCAL[s]
            out += [*p, *Rotation.from_matrix(R).as_rotvec(), *command[c + 7:c + PC]]
        return np.asarray(out, dtype=np.float64)

    # ---- what the model sees after a goal
    def feedback(self):
        out, palms, tips = {}, self.measured_palms(), self.measured_tips()
        for i, s in enumerate(HANDS):
            g = self._pose_goal.get(s)
            if not g:
                continue
            R = matrix(s, *g[3:6]); point = np.asarray(g[:3], float); wrist = point - R @ W.GRASP_LOCAL[s]; palm = point + palm_from_grasp(s, R)
            d = {"palm": {"target_xyz": palm.round(4).tolist(), "off_m": round(float(np.linalg.norm(palms[s] - palm)), 4)}}
            if self._tips[s]:
                Rm = self.m.palm_R[s]; wm = self.m.palm_p[s]
                shape = self._hand_goal.get(s); want = self.ik.tips(s, shape) if shape is not None else {}
                ramp = self._last[i * PC + 7:(i + 1) * PC] if self._last is not None else None
                fp = {}
                for f, loc in self._tips[s].items():
                    e = {"target_xyz": (wrist + R @ loc).round(4).tolist(), "off_m": round(float(np.linalg.norm(np.array(tips[s][f]["xyz"]) - wrist - R @ loc)), 4),
                         "out_of_reach_m": self.tip_miss[s].get(f, (self.report.get(s) or {}).get(f)),
                         "hand_part_m": round(float(np.linalg.norm((wrist + R @ loc) - (wm + Rm @ loc))), 4)}
                    if f in want:
                        e["finger_to_go_m"] = round(float(np.linalg.norm(tips[s][f]["local"] - want[f])), 4)
                        e["finger_moving"] = bool(ramp is not None and np.max(np.abs(ramp[self.ik.cols[f]] - shape[self.ik.cols[f]])) > 0.01)
                    fp[f] = e
                d["fingertips"] = fp
            d["kept_targets"] = [f for f in FINGERS if f not in self._named.get(s, set())]
            if s in self.arm_miss and not self.arm_miss[s]["ok"]:
                error = self.arm_miss[s]
                d["arm_pose_out_of_reach"] = {"m": error["position_error_m"], "deg": error["angle_error_deg"]}
            out[s] = d
        return out
