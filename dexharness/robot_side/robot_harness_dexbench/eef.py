# SPDX-FileCopyrightText: Copyright 2026 KRAFTON AI
# SPDX-FileCopyrightText: Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified by the DexHarness authors. Parts are adapted from RLWRLD/DexBench
# source/dexbench_arena/dexbench_arena_vlm_agent/adapters.py. See NOTICE.md.

"""End effectors for both arms and hands.

The adapter extends the fingertip controller with a palm target and inverse kinematics.
Pad targets move with the hand. A goal without new pad targets retains finger commands.
The range of backward bending is capped at BACK_RAD.
"""
from __future__ import annotations

import numpy as np
import pinocchio as pin
import torch
from pydantic import create_model

from dexbench_arena_vlm_agent import adapters as X
from dexbench_arena_vlm_agent.upstream.action_adapter import InvalidAgentResponse
from robot_harness_dexbench.fingertips import AXES, MARGIN_M, FingertipGoalAdapter

PALM = {"right": np.array([-0.085, -0.020, 0.018]), "left": np.array([-0.085, 0.020, 0.018])}
"""The centre of the palm's inner face from the grasp point, hand at orientation (0, 0, 0), hand axes (x forward, y left, z up): from the palm
mesh (r_wrist.STL / l_wrist.STL) on DexBench's robot model, the middle of the four finger roots' width and 8.5 cm behind the grasp point, on
the face (it faces -z, tilted about 13 degrees toward the fingers)."""
ARM_TOL_M, ARM_TOL_RAD = 1e-4, 1e-3
PINK_ROT_WEIGHT = 0.125  # DexBench's arm IK (Pink) weighs position 8 and orientation 1, so 1 rad counts as 1/8 m
FINGER_ITERS = 25    # damped least squares iterations per finger, from the goal's shape
ARRIVED_M, ARRIVED_DEG = 0.001, 0.5  # the setpoint has reached the goal's pose ...
SETTLED_M = 0.0005   # ... and the measured hand moved less than this in the last control step (15 mm/s): then the fingers named by the goal make up for the arm's error, once in that goal
CAP_M = 0.03         # a pad's aim moves at most this far from where the hand's shape puts it
BACK_RAD = 0.5236    # 30 degrees: the most a finger's bending joint is solved back past straight


def natural_range(ik):
    """Raise the finger IK's lower limits of the bending joints to -BACK_RAD (the robot model's own limits are kept in ik.lo_model)."""
    if not hasattr(ik, "lo_model"):
        ik.lo_model = {k: v.copy() for k, v in ik.lo.items()}
    for (s, f), lo in ik.lo_model.items():
        bend = np.array(["abd" not in ik.suffixes[c] for c in ik.cols[f]])
        ik.lo[s, f] = np.where(bend, np.maximum(lo, -BACK_RAD), lo)


def angle_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0))))


def palm_from_grasp(side, R):
    """The palm centre minus the grasp point, for a hand whose wrist rotation is R."""
    return R @ X.ZERO_ROTATION[side].T @ PALM[side]


class ArmIK:
    """How close the 7 arm joints of one side bring its wrist frame to a pose in the model's base frame, the rest of the robot as given."""

    def __init__(self, urdf, names):
        self.m = pin.buildModelFromUrdf(str(urdf)); self.d = self.m.createData(); names = list(names)
        pairs = [(self.m.joints[j].idx_q, names.index(self.m.names[j])) for j in range(1, self.m.njoints) if self.m.names[j] in names]
        self.qi, self.si = [p[0] for p in pairs], [p[1] for p in pairs]
        self.v = {}
        for s in X.HANDS:
            ids = [self.m.getJointId(f"{s}_arm_{k}") for k in range(7)]
            assert all(0 < j < self.m.njoints for j in ids), f"arm joints missing for {s}"
            self.v[s] = [self.m.joints[j].idx_v for j in ids]
        self.wrist = {s: self.m.getFrameId(f"{s}_wrist_frame") for s in X.HANDS}
        assert all(i < len(self.m.frames) for i in self.wrist.values()), "wrist frames missing"

    def config(self, joints):
        """The model's configuration for the simulator's joint values (its own order)."""
        q = pin.neutral(self.m); q[self.qi] = np.asarray(joints, dtype=float)[self.si]; return q

    def reach(self, q, side, p, R, lo, hi, rw, iters=200, restarts=8):
        """The closest wrist pose the 7 joints allow to (p, R), for the reach report: least squares from q's arm, the middle of the ranges and
        `restarts` fixed random configurations within the limits, `iters` iterations each. `rw` is metres per radian. Return the best
        errors in metres and radians."""
        v = self.v[side]; l, h = np.asarray(lo, float), np.asarray(hi, float)
        rng = np.random.default_rng(7); best = None
        for a in [q[v], (l + h) / 2] + [rng.uniform(l, h) for _ in range(restarts)]:
            s = q.copy(); s[v] = a; ep, er = self._solve(s, side, p, R, l, h, rw, iters)
            if best is None or ep + rw * er < best[0] + rw * best[1]:
                best = (ep, er)
            if ep < 0.001 and er < 0.0035:
                break
        return best

    def _solve(self, q, side, p, R, lo, hi, rw, iters):
        """Least squares from the arm in q. Return the metres and radians off at the best iterate."""
        q = q.copy(); v = self.v[side]; f = self.wrist[side]; best = None
        q[v] = np.clip(q[v], lo, hi); w = np.array([1.0, 1.0, 1.0, rw, rw, rw])
        for _ in range(iters):
            pin.forwardKinematics(self.m, self.d, q); pin.updateFramePlacement(self.m, self.d, f); M = self.d.oMf[f]
            e = np.concatenate([p - M.translation, pin.log3(R @ M.rotation.T)]); ep, er = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
            score = ep + rw * er
            if best is None or score < best[0]:
                best = (score, ep, er)
            if ep < ARM_TOL_M and er < ARM_TOL_RAD:
                break
            J = pin.computeFrameJacobian(self.m, self.d, q, f, pin.LOCAL_WORLD_ALIGNED)[:, v] * w[:, None]
            lam = 1e-6 + 1e-3 * score ** 2
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), w * e)
            q[v] = np.clip(q[v] + np.clip(dq, -0.3, 0.3), lo, hi)
        return best[1], best[2]


class EefGoalAdapter(FingertipGoalAdapter):
    """DexBench's EefGoalAdapter with the fingertip option, a palm target, a reach check per goal and the finger solve once the hand settles."""

    eef_mode = True

    def __init__(self, **kw):
        super().__init__(**kw); self._eef_fields()

    def _eef_fields(self):
        extra = {f"{s}_palm_{a}": (float | None, None) for s in X.HANDS for a in AXES}
        self.response_model = create_model("Goal", __base__=self.response_model, **extra)

    def _bind(self) -> None:
        super()._bind(); self._eef_bind()

    def _eef_bind(self):
        from dexbench_arena.embodiments.rby1_wuji2.pinocchio_urdf import get_rby1_wuji2_pinocchio_urdf_path
        self.arm_ik = ArmIK(get_rby1_wuji2_pinocchio_urdf_path(), self._names)
        c = self.controller; order = list(c.settings.layout.arm_joint_names); lim = c._limits[0].numpy().astype(float)
        self._arm_sim = {s: [self._names.index(f"{s}_arm_{k}") for k in range(7)] for s in X.HANDS}
        self._arm_lim = {s: (lim[[order.index(f"{s}_arm_{k}") for k in range(7)], 0], lim[[order.index(f"{s}_arm_{k}") for k in range(7)], 1]) for s in X.HANDS}
        self._eef_reset()

    def reset(self) -> None:
        super().reset(); self._eef_reset()

    def _eef_reset(self):
        if hasattr(self, "ik"): natural_range(self.ik)  # the first reset comes before _bind makes the finger IK; _eef_bind resets again
        self.arm_miss, self.tip_miss, self._was, self._latch = {}, {s: {} for s in X.HANDS}, {}, {}
        self._named, self._goal_no = {s: set() for s in X.HANDS}, 0  # the pad targets the last goal named per hand, and its number
        self._frozen, self._hold_pose, self._hold_hand, self._hold_body = set(), {}, {}, None  # hands stopped early in this goal, and where
        self._arm_hold, self._arm_hold_new = {}, set()  # per stopped hand its 7 arm joint targets, held until a goal gives that hand a new pose

    def freeze(self, side, pose, hand):
        """Hand `side` stopped early: its pose and finger joint targets become its last targets (a later goal that leaves its fields out keeps
        them), and no finger of it is solved again in this goal."""
        self._frozen.add(side); self._hold_pose[side] = [float(v) for v in pose]; self._hold_hand[side] = np.array(hand, dtype=float)
        self._arm_hold.pop(side, None); self._arm_hold_new.add(side)  # the next step's arm joint targets (Pink's, towards the measured pose) are kept

    def freeze_body(self, body): self._hold_body = np.array(body, dtype=float)

    # ---- goals
    def decode_command(self, response, proprioception: dict) -> np.ndarray:
        """A palm target becomes the grasp point of the same hand pose; the rest is the fingertip option's and DexBench's."""
        for s in self._hold_pose:  # a hand stopped early continues from where it was held, not from its old goal
            self._pose_goal[s] = list(self._hold_pose[s]); self._hand_goal[s] = self._hold_hand[s].copy()
        if self._hold_body is not None:
            self._body_goal = self._hold_body.copy()
        upd, lo, hi = {}, *X.WORKSPACES[self.reference_frame]
        for s in X.HANDS:
            v = [getattr(response, f"{s}_palm_{a}") for a in AXES]
            if all(x is None for x in v):
                continue
            if any(x is None for x in v):
                raise InvalidAgentResponse(f"{s}_palm: give its x, y and z together")
            if any(getattr(response, f"{s}_{a}") is not None for a in AXES):
                raise InvalidAgentResponse(f"{s}: give the palm or the grasp point in one goal, not both")
            for a, x, l, h in zip(AXES, v, lo, hi):
                if not l - MARGIN_M <= x <= h + MARGIN_M:
                    raise InvalidAgentResponse(f"{s}_palm_{a}={x} is outside its bounds [{X._fmt(l - MARGIN_M)}, {X._fmt(h + MARGIN_M)}]")
            last = self._pose_goal.get(s) or [proprioception[f"{s}_{a}"] for a in X.EEF_AXES]
            ang = [getattr(response, f"{s}_{a}") if getattr(response, f"{s}_{a}") is not None else last[3 + i] for i, a in enumerate(X.EEF_AXES[3:])]
            g = np.array(v, dtype=float) - palm_from_grasp(s, X._matrix(s, *ang))
            upd.update({f"{s}_{a}": float(g[i]) for i, a in enumerate(AXES)})
        if upd:
            response = response.model_copy(update=upd)
        named = {s: {f for f in X.FINGERS if getattr(response, f"{s}_{f}_x", None) is not None} for s in X.HANDS}
        goal = super().decode_command(response, proprioception)
        self._goal_no += 1; self._named = named  # only a goal that was taken (a refused one changes nothing)
        for s in X.HANDS:  # a hand whose pose this goal names leaves its held arm joints to Pink again
            if any(getattr(response, f"{s}_{a}", None) is not None for a in X.EEF_AXES):
                self._arm_hold.pop(s, None); self._arm_hold_new.discard(s)
        self._reach_check(goal)
        self._frozen, self._hold_pose, self._hold_hand, self._hold_body = set(), {}, {}, None
        return goal

    # ---- every control step
    def _rot(self, quat): return X.math_utils.matrix_from_quat(torch.as_tensor(np.asarray(quat, dtype=np.float64)))[...].numpy().reshape(3, 3).astype(float)

    def compute_command(self, goal: np.ndarray, proprioception: dict) -> np.ndarray:
        if any(self._tips.values()):
            n, per_cmd, poses = 6 + len(self._suffixes), 7 + len(self._suffixes), self._grasp_poses()
            for i, s in enumerate(X.HANDS):
                if not self._tips[s] or s in self._frozen:  # a hand stopped early keeps the finger targets it was frozen with
                    continue
                if self._last is not None:  # the setpoint on its way (the last step's), else the goal's pose
                    c = i * per_cmd; ps, Rs = np.asarray(self._last[c:c + 3], float), self._rot(self._last[c + 3:c + 7])
                else:
                    ps, Rs = np.asarray(goal[i * n:i * n + 3], float), X._matrix(s, *goal[i * n + 3:i * n + 6])
                gp, gR = np.asarray(goal[i * n:i * n + 3], float), X._matrix(s, *goal[i * n + 3:i * n + 6])
                point, quat = poses[s]; Rm = X.math_utils.matrix_from_quat(quat)[0].numpy().astype(float); pm = point[0].numpy().astype(float)
                arrived = np.linalg.norm(ps - gp) < ARRIVED_M and angle_deg(Rs, gR) < ARRIVED_DEG
                settled = s in self._was and np.linalg.norm(pm - self._was[s]) < SETTLED_M; self._was[s] = pm
                named = [f for f in self._tips[s] if f in self._named.get(s, ())]
                if not named:
                    continue  # this goal names no pad target of this hand: its finger commands stay exactly as they are
                key = self._goal_no
                held = self._latch.get(s)
                if held is None or held[0] != key:  # a new goal naming this hand's pads: those fingers wait for the hand again, within this goal only
                    held = self._latch[s] = [key, None]; self.tip_miss[s] = {}
                if held[1] is None:
                    if not (arrived and settled):
                        continue  # travelling or still moving: the shape the fingertip option solved when the goal came (kept in the goal's hand part)
                    off = self._offset_np(s); ws = ps - Rs @ off; wm = pm - Rm @ off
                    hand = np.array(goal[i * n + 6:(i + 1) * n], dtype=float)
                    for f in named:
                        local = self._tips[s][f]; d = Rm.T @ (ws + Rs @ local - wm) - local; k = float(np.linalg.norm(d)); d = d * min(1.0, CAP_M / k) if k > 0 else d
                        q4, miss = self.ik._solve(s, f, local + d, hand, iters=FINGER_ITERS)
                        hand[self.ik.cols[f]] = q4; self.tip_miss[s][f] = round(miss, 4)
                    held[1] = hand
                goal[i * n + 6:(i + 1) * n] = held[1]; self._hand_goal[s] = held[1].copy()
        return super().compute_command(goal, proprioception)

    def _reach_check(self, goal):
        """Whether each hand's commanded pose lies within what its arm's 7 joints allow: ArmIK.reach (least squares from the measured arm, the
        middle of the ranges and 8 fixed random starts, weighted as Pink weighs position and orientation), once per goal; `arm_miss` is how far the
        closest pose they allow is from it."""
        n = 6 + len(self._suffixes); joints = np.asarray(self._joint_pos(), dtype=float); q = self.arm_ik.config(joints)
        if self.reference_frame != "base":
            self._kinematics.update(self._joint_pos()[self._pink_order])
        frame = self._frame()
        for i, s in enumerate(X.HANDS):
            g = goal[i * n:i * n + 6]
            pose = (torch.as_tensor(np.asarray(g[:3], dtype=np.float64))[None], X.math_utils.quat_from_matrix(torch.as_tensor(X._matrix(s, *g[3:6])))[None])
            if frame is not None:
                pose = X.math_utils.combine_frame_transforms(*frame, *pose)
            position, quat = X.math_utils.combine_frame_transforms(*pose, -self._offset[s])
            p, R = position[0].numpy().astype(float), X.math_utils.matrix_from_quat(quat)[0].numpy().astype(float)
            ep, er = self.arm_ik.reach(q, s, p, R, *self._arm_lim[s], rw=PINK_ROT_WEIGHT)
            self.arm_miss[s] = (round(ep, 4), round(float(np.degrees(er)), 2))

    def command_to_action(self, env, command: np.ndarray) -> torch.Tensor:
        action = super().command_to_action(env, command)  # DexBench's: Pink for the arms, hand and body targets passed through
        if self._arm_hold or self._arm_hold_new:  # a stopped hand's arm keeps fixed joint targets (Pink starts every step from the measured
            # joints, so a push that moves the arm would otherwise shift its next target)
            term = self.controller._term; cols = list(range(len(self._names))) if isinstance(term._joint_ids, slice) else [int(j) for j in term._joint_ids]
            shape = action.shape; values = action.detach().clone().to(torch.float64).reshape(1, -1) * term._scale + term._offset
            for s in list(self._arm_hold_new):
                self._arm_hold[s] = np.array([float(values[0, cols.index(j)]) for j in self._arm_sim[s]]); self._arm_hold_new.discard(s)
            for s, held in self._arm_hold.items():
                for k, j in enumerate(self._arm_sim[s]):
                    values[:, cols.index(j)] = float(held[k])
            action = ((values - term._offset) / term._scale).reshape(shape).to(action.dtype)
        return action

    # ---- what the model sees
    def measured_palms(self):
        """Per hand, the palm centre as measured, in the reference frame."""
        out = {}
        for s, (point, quat) in self._grasp_poses().items():
            R = X.math_utils.matrix_from_quat(quat)[0].numpy().astype(float); out[s] = point[0].numpy().astype(float) + palm_from_grasp(s, R)
        return out

    def state(self) -> dict:
        state = super().state()
        state.update({f"{s}_palm": p.round(4).tolist() for s, p in self.measured_palms().items()})
        return state

    def feedback(self):
        """Per hand: the palm's and each pad's distance from where the goal puts it, in the reference frame (`off_m`: the error that counts,
        the arm's included), how far a pad's target lay out of its finger's reach, and how far the arm stayed from the commanded pose."""
        out, palms, tips, poses, pc = {}, self.measured_palms(), self.measured_tips(), self._grasp_poses(), 7 + len(self._suffixes)
        for i, s in enumerate(X.HANDS):
            g = self._pose_goal.get(s)
            if not g:
                continue
            R = X._matrix(s, *g[3:6]); point = np.asarray(g[:3], float); wrist = point - R @ self._offset_np(s); palm = point + palm_from_grasp(s, R)
            d = {"palm": {"target_xyz": palm.round(4).tolist(), "off_m": round(float(np.linalg.norm(palms[s] - palm)), 4)}}
            if self._tips[s]:
                pm, qm = poses[s]; Rm = X.math_utils.matrix_from_quat(qm)[0].numpy().astype(float); wm = pm[0].numpy().astype(float) - Rm @ self._offset_np(s)
                shape = self._hand_goal.get(s); want = self.ik.tips(s, shape) if shape is not None else {}  # where the commanded finger shape puts each pad in the hand
                ramp = self._last[i * pc + 7:(i + 1) * pc] if self._last is not None else None
                d["fingertips"] = {f: {"target_xyz": (wrist + R @ loc).round(4).tolist(), "off_m": round(float(np.linalg.norm(np.array(tips[s][f]["xyz"]) - wrist - R @ loc)), 4),
                                       "out_of_reach_m": self.tip_miss[s].get(f, (self.report.get(s) or {}).get(f)),
                                       "hand_part_m": round(float(np.linalg.norm((wrist + R @ loc) - (wm + Rm @ loc))), 4),
                                       **({"finger_to_go_m": round(float(np.linalg.norm(tips[s][f]["local"] - want[f])), 4),
                                           "finger_moving": bool(ramp is not None and np.max(np.abs(ramp[self.ik.cols[f]] - shape[self.ik.cols[f]])) > 0.01)} if f in want else {})}
                                   for f, loc in self._tips[s].items()}
            d["kept_targets"] = [f for f in X.FINGERS if f not in self._named.get(s, set())]
            if s in self.arm_miss and (self.arm_miss[s][0] > 0.005 or self.arm_miss[s][1] > 3):
                d["arm_pose_out_of_reach"] = {"m": self.arm_miss[s][0], "deg": self.arm_miss[s][1]}
            out[s] = d
        return out
