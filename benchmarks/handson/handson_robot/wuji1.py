# SPDX-FileCopyrightText: Copyright 2026 KRAFTON AI
# SPDX-FileCopyrightText: Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified by the DexHarness authors. Parts are adapted from RLWRLD/DexBench
# source/dexbench_arena/dexbench_arena_vlm_agent/adapters.py. See NOTICE.md.

"""Wuji Hand 1 on the ROKAE arm (HandsOn): hand frame, pads, palm, grasp point, the fixed grasp, finger IK, and the arm's reach.

Ports `FingerIK` (fingertips.py) and `natural_range` and `ArmIK` (eef.py) of the DexBench robot side from the RB-Y1 / Wuji Hand 2
URDF to HandsOn's own MJCF (kin.py). The finger IK works in the palm frame `<side>_palm_link`, which is also the frame EEF52 commands.

Frames (palm_link, both hands, from the MJCF): the fingers extend along +z, they bend toward +x (the palm
faces +x), the thumb sits on +y for the right hand and on -y for the left hand.
"""
from __future__ import annotations

import itertools

import numpy as np

from .kin import robot

HANDS = ("left", "right")  # the harness's order (DexBench X.HANDS); EEF52 itself is right, then left
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_NO = {f: i + 1 for i, f in enumerate(FINGERS)}  # finger1 = thumb ... finger5 = pinky
SUFFIXES = [f"{p}{j}" for f, p in zip(FINGERS, ("thumb_", "index_finger_", "middle_finger_", "ring_finger_", "pinky_"))
            for j in (("cmc_flex", "cmc_abd", "mcp", "ip") if f == "thumb" else ("mcp_flex", "mcp_abd", "pip", "dip"))]
"""The 20 hand joints by meaning, in EEF52's order (finger-major, handson/eef52.py hand_indices): `<side>_finger<f>_joint<j>`."""
FINGER_COLS = {f: [4 * i + k for k in range(4)] for i, f in enumerate(FINGERS)}

PAD_LOCAL = {f: np.array([0.0065, 0.0, 0.0231]) if f == "thumb" else np.array([0.0062, 0.0, 0.0190]) for f in FINGERS}
"""Centre of each fingertip pad's outer surface in its `<side>_finger<n>_link4` frame (metres): on the tip mesh's +x face (the face a
bending finger turns toward), 10 mm from the tip along the finger, in the middle of the 15 mm wide tip."""

R0 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
"""palm_link axes in the world at orientation (0, 0, 0), both hands: the straight-down hand, fingers forward (+x), palm down (-z),
thumb of the right hand toward +y (the robot's left), of the left hand toward -y. Columns: palm x (palm normal) -> -z, palm y -> +y,
palm z (fingers) -> +x."""

_EG_WUJI2 = {"thumb_cmc_flex": 1.404, "index_finger_mcp_flex": 0.395, "middle_finger_mcp_flex": 0.420, "ring_finger_mcp_flex": 0.581,
             "pinky_mcp_flex": 0.646, "thumb_cmc_abd": -0.252, "index_finger_mcp_abd": 0.280, "middle_finger_mcp_abd": 0.100,
             "ring_finger_mcp_abd": -0.184, "pinky_mcp_abd": -0.297, "thumb_mcp": 0.175, "index_finger_pip": 0.760,
             "middle_finger_pip": 0.763, "ring_finger_pip": 1.122, "pinky_pip": 0.935, "thumb_ip": 0.161,
             "index_finger_dip": 0.727, "middle_finger_dip": 0.675, "ring_finger_dip": 0.911, "pinky_dip": 1.134}
"""DexBench's one fixed grasp (dexbench_arena_vlm_agent/adapters.py EIGENGRASP, Wuji Hand 2), by joint meaning."""
EIGENGRASP = {
    "right": np.array([-_EG_WUJI2[s] if "abd" in s else _EG_WUJI2[s] for s in SUFFIXES]),
    "left": np.array([-_EG_WUJI2[s] if s == "thumb_cmc_abd" else _EG_WUJI2[s] for s in SUFFIXES]),
}
"""The same fixed grasp on Wuji Hand 1 per hand, EEF52 order, with the side-to-side (abd) joints' signs made to turn as on Wuji Hand 2.
In Wuji 1's MJCF every abd axis is +y of its link except the left thumb's (-y): the right hand needs all five abd values negated, the
left hand only the thumb's (its four finger abd joints are not mirrored). As is, thumb_cmc_abd -0.252 lies outside Wuji 1's range
[-0.139, 0.932] on both hands; with these signs both hands close mirror-alike, every pad within 2.5 cm of the pads' centre. It names what `closure` 0..1 means; the model cannot command it (no_grasp)."""
EIGENGRASP_MAX = float(np.max(np.abs(EIGENGRASP["right"])))  # the largest joint travel of a full close (thumb_cmc_flex, 1.404 rad), both hands
GRASP_CLOSURE = 0.375
"""The grasp point is the centre of the five pads at this closure of the fixed grasp (between a quarter and half closed)."""

BACK_RAD = 0.5236  # as in eef.py: a bending joint is solved back at most 30 degrees past straight
MARGIN_M = 0.20    # a pad or palm target may lie this far outside the grasp point's box
WORKSPACE = (np.array([-1.60, -1.10, 0.45]), np.array([0.10, 1.10, 2.20]))
"""World box (min, max) a grasp point target must lie in: the reach of either arm with its hand at any orientation, rounded out to 5 cm."""


class FingerIK:
    """Pad positions in the palm frame, and the 4 joints of one finger that put its pad at a
    point (damped least squares within the joint limits, a small pull toward where the finger starts). The chain below the palm does
    not depend on the arm."""

    def __init__(self):
        self.rb = {s: robot(s) for s in HANDS}
        self.suffixes = list(SUFFIXES); self.cols = dict(FINGER_COLS)
        self.lo, self.hi, self.names = {}, {}, {}
        for s in HANDS:
            for f in FINGERS:
                n = [f"{s}_finger{FINGER_NO[f]}_joint{j}" for j in range(1, 5)]
                self.names[s, f] = n
                self.lo[s, f], self.hi[s, f] = (v.copy() for v in self.rb[s].limits(n))
        natural_range(self)

    def _palm_frames(self, side, hand):
        rb = self.rb[side]; q = dict(zip(rb.hand_joints, np.asarray(hand, float)))
        F = rb.fk(q); P = np.linalg.inv(F[f"{side}_palm_link"])
        return P, F, q

    def tips(self, side, hand):
        """{finger: pad centre in the palm frame} for the 20 hand joints `hand` (EEF52 order)."""
        P, F, _ = self._palm_frames(side, hand)
        return {f: (P @ F[f"{side}_finger{FINGER_NO[f]}_link4"] @ np.append(PAD_LOCAL[f], 1.0))[:3] for f in FINGERS}

    def _tip_jac(self, side, finger, hand):
        rb = self.rb[side]; q = dict(zip(rb.hand_joints, np.asarray(hand, float)))
        palm = rb.fk(q, upto=f"{side}_palm_link")[f"{side}_palm_link"]; P = np.linalg.inv(palm)
        p, J = rb.point_jacobian(q, f"{side}_finger{FINGER_NO[finger]}_link4", PAD_LOCAL[finger], self.names[side, finger])
        return (P @ np.append(p, 1.0))[:3], P[:3, :3] @ J

    def solve(self, side, finger, target, hand):
        """(4 joint values, metres the pad stays from `target`) for `finger` from the 20 joints `hand`; when that start ends more than
        2 mm away, also from the open finger and the middle of its ranges, then a 3x3x3x3 grid, and the closest result is kept."""
        best = self._solve(side, finger, target, hand)
        if best[1] > 0.002:
            for q in (np.zeros(len(hand)), None):
                h = np.array(hand, dtype=float); c = self.cols[finger]
                h[c] = np.clip(0.0, self.lo[side, finger], self.hi[side, finger]) if q is not None else (self.lo[side, finger] + self.hi[side, finger]) / 2
                r = self._solve(side, finger, target, h, pull=0.0)
                if r[1] < best[1] - 1e-4:
                    best = r
        if best[1] > 0.002:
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
        lo, hi = self.lo[side, finger], self.hi[side, finger]
        start = hand[c].copy(); q4 = np.clip(start, lo, hi)
        for _ in range(iters):
            hand[c] = q4; p, Jw = self._tip_jac(side, finger, hand)
            e = target - p
            if np.linalg.norm(e) < 2e-4:
                break
            Jp = Jw.T @ np.linalg.inv(Jw @ Jw.T + damping * np.eye(3))
            dq = Jp @ e + (np.eye(4) - Jp @ Jw) @ (pull * (start - q4))
            q4 = np.clip(q4 + np.clip(dq, -0.3, 0.3), lo, hi)
        hand[c] = q4; reached = self.tips(side, hand)[finger]
        return q4, float(np.linalg.norm(target - reached))


def natural_range(ik):
    """A bending joint (all but the side-to-side one) is solved back at most BACK_RAD past straight; the model's own
    limits stay in ik.lo_model."""
    if not hasattr(ik, "lo_model"):
        ik.lo_model = {k: v.copy() for k, v in ik.lo.items()}
    for (s, f), lo in ik.lo_model.items():
        bend = np.array(["abd" not in ik.suffixes[c] for c in ik.cols[f]])
        ik.lo[s, f] = np.where(bend, np.maximum(lo, -BACK_RAD), lo)


def _hand_point(ik, side, hand):
    t = ik.tips(side, hand); return np.mean([t[f] for f in FINGERS], axis=0)


def build_geometry():
    """GRASP_LOCAL and PALM_LOCAL per side (palm frame), from the hand model."""
    ik = FingerIK()
    grasp = {s: _hand_point(ik, s, np.clip(GRASP_CLOSURE * EIGENGRASP[s], *ik.rb[s].limits(ik.rb[s].hand_joints))) for s in HANDS}
    palm = {}
    for s in HANDS:
        rb = ik.rb[s]
        roots = [rb.bodies[rb.index[f"{s}_finger{n}_link1"]].offset[:3, 3] for n in (2, 3, 4, 5)]
        y = float(np.mean([r[1] for r in roots]))
        z = 0.045  # halfway between the palm's base (z -0.009) and the knuckles (z 0.074 to 0.092)
        from .kin import mesh_vertices
        v = mesh_vertices(rb, f"{s}_palm_link"); near = v[(np.abs(v[:, 1] - y) < 0.004) & (np.abs(v[:, 2] - z) < 0.004)]
        palm[s] = np.array([float(near[:, 0].max()), y, z])
    return ik, grasp, palm


IK, GRASP_LOCAL, PALM_LOCAL = build_geometry()
"""GRASP_LOCAL: the grasp point in the palm frame (the five pads' centre at closure GRASP_CLOSURE). PALM_LOCAL: the centre of the palm's
inner face in the palm frame: the middle of the four finger roots' width, halfway up the palm, on the inner (+x) face."""


def closures(side, hand):
    """Per finger, how far `hand` (20 joints) is along the fixed grasp, 0 (open) to 1 (DexBench _closures)."""
    hand = np.asarray(hand, float); out = np.zeros(len(FINGERS))
    for i, f in enumerate(FINGERS):
        c = np.array(FINGER_COLS[f]); vec = EIGENGRASP[side][c]; moving = np.abs(vec) > 0.05
        if moving.any():
            out[i] = float(np.clip(np.mean(hand[c][moving] / vec[moving]), 0.0, 1.0))
    return out


class ArmIK:
    """The 7 ROKAE joints of one side that put its palm frame on a world pose, for the reach report."""

    def __init__(self):
        self.rb = {s: robot(s) for s in HANDS}
        self.lim = {s: self.rb[s].limits(self.rb[s].arm_joints) for s in HANDS}

    def pose(self, side, arm):
        rb = self.rb[side]; q = dict(zip(rb.arm_joints, arm))
        return rb.fk(q, upto=f"{side}_palm_link")[f"{side}_palm_link"]

    def _solve(self, side, q0, p, R, rw, iters):
        rb = self.rb[side]; lo, hi = self.lim[side]; q = np.clip(np.asarray(q0, float), lo, hi); best = None
        w = np.array([1.0, 1.0, 1.0, rw, rw, rw])
        for _ in range(iters):
            M, J = rb.frame_jacobian(dict(zip(rb.arm_joints, q)), f"{side}_palm_link", rb.arm_joints)
            dR = R @ M[:3, :3].T; ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
            rv = np.zeros(3) if ang < 1e-9 else ang / (2 * np.sin(ang)) * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
            e = np.concatenate([p - M[:3, 3], rv]); ep, er = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
            score = ep + rw * er
            if best is None or score < best[0]:
                best = (score, q.copy(), ep, er)
            if ep < 1e-4 and er < 1e-3:
                break
            Jw = J * w[:, None]; lam = 1e-6 + 1e-3 * score ** 2
            dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + lam * np.eye(6), w * e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), lo, hi)
        return best[1], best[2], best[3]

    def reach(self, side, q, p, R, rw=0.3, iters=200, restarts=8):
        """(metres off, radians off) of the closest palm pose the 7 joints allow to (p, R): least squares from q, the
        middle of the ranges and `restarts` fixed random configurations within the limits."""
        lo, hi = self.lim[side]; rng = np.random.default_rng(7); best = None
        starts = ([np.asarray(q, float)] if q is not None else []) + [(lo + hi) / 2] + [rng.uniform(lo, hi) for _ in range(restarts)]
        for a in starts:
            _, ep, er = self._solve(side, a, p, R, rw, iters)
            if best is None or ep + rw * er < best[0] + rw * best[1]:
                best = (ep, er)
            if ep < 0.001 and er < 0.0035:
                break
        return best
