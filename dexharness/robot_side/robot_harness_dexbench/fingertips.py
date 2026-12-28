# SPDX-FileCopyrightText: Copyright 2026 KRAFTON AI
# SPDX-FileCopyrightText: Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified by the DexHarness authors. Parts are adapted from RLWRLD/DexBench
# source/dexbench_arena/dexbench_arena_vlm_agent/adapters.py. See NOTICE.md.

"""Fingertip targets: the five pads of each hand, solved by inverse kinematics on DexBench's own robot model.

Everything else is DexBench's EefGoalAdapter unchanged (the arm IK, the speed limits, how hand joint targets are approached, the body
joints). Only the 20 joint targets of a hand that is given fingertips come from this IK instead of the fixed grasp shape. A
fingertip target is read in the reference frame at the pose this same goal gives the hand, then kept in the hand's own frame, so
the fingers keep their shape when the hand moves on. This departs from DexBench's standard interface.
"""
from __future__ import annotations

import itertools

import numpy as np
import pinocchio as pin
from pydantic import create_model

from dexbench_arena.embodiments.rby1_wuji2.pinocchio_urdf import get_rby1_wuji2_pinocchio_urdf_path
from dexbench_arena_vlm_agent import adapters as X
from dexbench_arena_vlm_agent.upstream.action_adapter import InvalidAgentResponse

AXES = ("x", "y", "z")
MARGIN_M = 0.20  # a fingertip target may lie this far outside the grasp point's box


def tip_frame(side, finger): return f"{side}_{X._FINGER_PREFIX[finger]}tip_sensor_frame"


def pad_offset(side, finger):
    """The centre of the pad's outer surface in the pad body's frame (metres, from the pad's mesh). That frame itself sits on the last finger joint, not at the fingertip."""
    y, z = (0.0095, -0.0174) if finger == "thumb" else (0.0073, -0.0155)
    return np.array([0.0, y if side == "right" else -y, z])


class FingerIK:
    """Fingertip pad positions in the wrist frame, and the 4 joints of one finger that put its pad at a point (damped least
    squares within the joint limits, a small pull toward where the finger starts). The chain below the wrist does not depend on
    the arm, torso or base, so the rest of the model stays at zero."""

    def __init__(self, suffixes):
        self.m = pin.buildModelFromUrdf(str(get_rby1_wuji2_pinocchio_urdf_path())); self.tip = {}
        for s, f in itertools.product(X.HANDS, X.FINGERS):
            i = self.m.getFrameId(tip_frame(s, f)); assert i < len(self.m.frames), f"frame missing for {s} {f}"; b = self.m.frames[i]
            self.tip[s, f] = self.m.addFrame(pin.Frame(f"{s}_{f}_pad_centre", b.parentJoint, i, b.placement * pin.SE3(np.eye(3), pad_offset(s, f)), pin.FrameType.OP_FRAME))
        self.d = self.m.createData()
        self.q = pin.neutral(self.m); self.suffixes = list(suffixes)
        self.cols = {f: [i for i, s in enumerate(self.suffixes) if s.startswith(X._FINGER_PREFIX[f])] for f in X.FINGERS}
        self.wrist = {s: self.m.getFrameId(f"{s}_wrist_frame") for s in X.HANDS}
        for k, i in self.wrist.items():
            assert i < len(self.m.frames), f"frame missing for {k}"
        self.jq, self.jv, self.lo, self.hi = {}, {}, {}, {}
        for s in X.HANDS:
            for f in X.FINGERS:
                ids = [self.m.getJointId(f"{s}_{self.suffixes[c]}") for c in self.cols[f]]
                assert all(0 < j < self.m.njoints for j in ids), f"joints missing for {s} {f}"
                self.jq[s, f] = [self.m.joints[j].idx_q for j in ids]; self.jv[s, f] = [self.m.joints[j].idx_v for j in ids]
                self.lo[s, f] = self.m.lowerPositionLimit[self.jq[s, f]].copy(); self.hi[s, f] = self.m.upperPositionLimit[self.jq[s, f]].copy()

    def _set(self, side, hand):
        for f in X.FINGERS:
            self.q[self.jq[side, f]] = np.asarray(hand)[self.cols[f]]
        pin.forwardKinematics(self.m, self.d, self.q); pin.updateFramePlacements(self.m, self.d)

    def tips(self, side, hand):
        """{finger: pad position in the wrist frame} for the 20 hand joints `hand` (adapter suffix order)."""
        self._set(side, hand); w = self.d.oMf[self.wrist[side]]
        return {f: w.actInv(self.d.oMf[self.tip[side, f]].translation).copy() for f in X.FINGERS}

    def solve(self, side, finger, target, hand):
        """(4 joint values, metres the pad stays from `target`) for `finger`, from the 20 joints `hand`; when that start ends more
        than 2 mm away, also from the open hand and from the middle of the joint ranges, and the closest result is kept."""
        best = self._solve(side, finger, target, hand)
        if best[1] > 0.002:
            for q in (np.zeros(len(hand)), None):
                h = np.array(hand, dtype=float); c = self.cols[finger]
                h[c] = 0.0 if q is not None else (self.lo[side, finger] + self.hi[side, finger]) / 2
                r = self._solve(side, finger, target, h, pull=0.0)
                if r[1] < best[1] - 1e-4:
                    best = r
        if best[1] > 0.002:  # a far or bent-back target: a 3x3x3x3 grid of starts (a round trip test reached every such point)
            c = self.cols[finger]
            for g in itertools.product(*[np.linspace(l, u, 3) for l, u in zip(self.lo[side, finger], self.hi[side, finger])]):
                h = np.array(hand, dtype=float); h[c] = g; r = self._solve(side, finger, target, h, iters=60, pull=0.0)
                if r[1] < best[1] - 1e-4:
                    best = r
                if best[1] < 0.002:
                    break
        return best

    def _solve(self, side, finger, target, hand, iters=100, damping=1e-5, pull=0.1):
        target = np.asarray(target, dtype=float); hand = np.array(hand, dtype=float); c = self.cols[finger]
        start = hand[c].copy(); q4 = np.clip(start, self.lo[side, finger], self.hi[side, finger])
        for _ in range(iters):
            hand[c] = q4; self._set(side, hand)
            w = self.d.oMf[self.wrist[side]]; p = w.actInv(self.d.oMf[self.tip[side, finger]].translation)
            e = target - p
            if np.linalg.norm(e) < 2e-4:
                break
            J = pin.computeFrameJacobian(self.m, self.d, self.q, self.tip[side, finger], pin.LOCAL_WORLD_ALIGNED)[:3, self.jv[side, finger]]
            Jw = w.rotation.T @ J
            Jp = Jw.T @ np.linalg.inv(Jw @ Jw.T + damping * np.eye(3))  # damped pseudo-inverse; the fourth joint's freedom pulls toward the start
            dq = Jp @ e + (np.eye(4) - Jp @ Jw) @ (pull * (start - q4))
            q4 = np.clip(q4 + np.clip(dq, -0.3, 0.3), self.lo[side, finger], self.hi[side, finger])
        hand[c] = q4; reached = self.tips(side, hand)[finger]
        return q4, float(np.linalg.norm(target - reached))


class FingertipGoalAdapter(X.EefGoalAdapter):
    """DexBench's EefGoalAdapter with `<hand>_<finger>_x/_y/_z` added; a hand takes fingertips or grasp values in one goal."""

    def __init__(self, **kw):
        super().__init__(hand="generic", **kw)
        extra = {f"{s}_{f}_{a}": (float | None, None) for s in X.HANDS for f in X.FINGERS for a in AXES}
        self.response_model = create_model("Goal", __base__=self.response_model, **extra)
        self.tip_mode = True

    def _bind(self) -> None:
        super()._bind()
        self.ik = FingerIK(self._suffixes)

    def reset(self) -> None:
        super().reset()
        self._tips = {s: {} for s in X.HANDS}; self.report = {}

    def _offset_np(self, side): return self._offset[side][0].numpy().astype(float)

    def decode_command(self, response, proprioception: dict) -> np.ndarray:
        given = {s: {} for s in X.HANDS}; lo, hi = X.WORKSPACES[self.reference_frame]
        for s in X.HANDS:
            for f in X.FINGERS:
                v = [getattr(response, f"{s}_{f}_{a}") for a in AXES]
                if any(x is None for x in v) and any(x is not None for x in v):
                    raise InvalidAgentResponse(f"{s}_{f}: give its x, y and z together")
                if v[0] is None:
                    continue
                for a, x, l, h in zip(AXES, v, lo, hi):
                    if not l - MARGIN_M <= x <= h + MARGIN_M:
                        raise InvalidAgentResponse(f"{s}_{f}_{a}={x} is outside its bounds [{X._fmt(l - MARGIN_M)}, {X._fmt(h + MARGIN_M)}]")
                given[s][f] = np.array(v, dtype=float)
            grasp = [getattr(response, f"{s}_grasp")] + [getattr(response, f"{s}_grasp_{f}") for f in X.FINGERS]
            if given[s] and any(g is not None for g in grasp):
                raise InvalidAgentResponse(f"{s}: a hand takes fingertip targets or grasp values in one goal, not both")
            if any(g is not None for g in grasp):
                self._tips[s] = {}  # back to the grasp shape: earlier fingertip targets no longer hold
        goal = super().decode_command(response, proprioception)
        n = 6 + len(self._suffixes); self.report = {}
        for i, s in enumerate(X.HANDS):
            if not given[s]:
                continue
            pose = goal[i * n:i * n + 6]; R = X._matrix(s, *pose[3:6]); wrist = pose[:3] - R @ self._offset_np(s)
            hand = goal[i * n + 6:(i + 1) * n].copy(); self.report[s] = {}
            for f, t in given[s].items():
                local = R.T @ (t - wrist); self._tips[s][f] = local
                q4, miss = self.ik.solve(s, f, local, hand); hand[self.ik.cols[f]] = q4
                self.report[s][f] = round(miss, 4)
            goal[i * n + 6:(i + 1) * n] = hand; self._hand_goal[s] = hand
        return goal

    def measured_tips(self):
        """Per hand, each pad as measured: in the reference frame, and in the wrist frame (what a fingertip target is kept in)."""
        joints = self._joint_pos(); out = {}; poses = self._grasp_poses()
        for s in X.HANDS:
            hand = joints[self._hand_ids[s]]; local = self.ik.tips(s, hand)
            point, quat = poses[s]; R = X.math_utils.matrix_from_quat(quat)[0].numpy().astype(float)
            wrist = point[0].numpy().astype(float) - R @ self._offset_np(s)
            out[s] = {f: {"xyz": (wrist + R @ p).round(4).tolist(), "local": p} for f, p in local.items()}
        return out

    def state(self) -> dict:
        state = super().state()
        for s, tips in self.measured_tips().items():
            state.update({f"{s}_{f}_tip": v["xyz"] for f, v in tips.items()})
        return state

    def feedback(self):
        """Per hand given fingertips: how far each pad is from its target in the hand (short of it: touching something or out of
        reach), and how far the target was out of the finger's reach."""
        out = {}; tips = self.measured_tips()
        for s in X.HANDS:
            if self._tips[s]:
                out[s] = {f: {"from_target_m": round(float(np.linalg.norm(tips[s][f]["local"] - t)), 4), "out_of_reach_m": (self.report.get(s) or {}).get(f)}
                          for f, t in self._tips[s].items()}
        return out
