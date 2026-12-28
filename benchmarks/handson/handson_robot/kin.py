"""Kinematics of HandsOn's robot from its own MJCF (numpy only, no simulator).

The robot is HandsOn's `rokae_wuji1_{right,left}.xml` (ROKAE AR5-08 arm + Wuji Hand 1), read from the HandsOn checkout. Every body is
a fixed offset from its parent and at most one hinge joint at its origin (MJCF's `pos`/`quat`, joint `axis`/`range`). World frame =
the MJCF world = HandsOn's simulation world.
"""
from __future__ import annotations

import os
import struct
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

HANDSON = Path(os.environ["HANDSON_ROOT"]).expanduser().resolve() / "handson/handson"
XMLS = HANDSON / "sim/envs/xmls"
SIDES = ("right", "left")


def quat_wxyz_to_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_angle(axis, angle):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); c, s = np.cos(angle), np.sin(angle)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def T(R=None, p=None):
    m = np.eye(4)
    if R is not None:
        m[:3, :3] = R
    if p is not None:
        m[:3, 3] = p
    return m


class Body:
    __slots__ = ("name", "parent", "offset", "joint", "axis", "lo", "hi", "geoms")

    def __init__(self, name, parent, offset):
        self.name, self.parent, self.offset = name, parent, offset
        self.joint = self.axis = self.lo = self.hi = None
        self.geoms = []  # (mesh name, 4x4 in body frame, collides)


def _offset(el):
    p = np.array([float(v) for v in el.get("pos", "0 0 0").split()])
    if el.get("quat"):
        R = quat_wxyz_to_R([float(v) for v in el.get("quat").split()])
    elif el.get("euler"):
        e = [float(v) for v in el.get("euler").split()]
        assert not any(e), f"only zero euler offsets are expected, got {e} at {el.get('name')}"
        R = np.eye(3)
    else:
        R = np.eye(3)
    return T(R, p)


class Robot:
    """One side's arm + hand as a body tree."""

    def __init__(self, side):
        assert side in SIDES
        self.side = side
        root = ET.parse(XMLS / f"rokae_wuji1_{side}.xml").getroot()
        inertia = root.find(f".//body[@name='{side}_palm_link']/inertial")
        self.palm_com = _offset(inertia)[:3, 3]
        self.meshes = {m.get("name"): m.get("file") for m in root.iter("mesh")}
        self.bodies: list[Body] = []
        self.index = {}

        def walk(el, parent):
            b = Body(el.get("name"), parent, _offset(el))
            for j in el.findall("joint"):
                assert b.joint is None and j.get("type", "hinge") == "hinge" and j.get("pos", "0 0 0") == "0 0 0"
                b.joint, b.axis = j.get("name"), np.array([float(v) for v in j.get("axis").split()])
                b.lo, b.hi = (float(v) for v in j.get("range").split())
            for g in el.findall("geom"):
                if g.get("mesh"):
                    b.geoms.append((g.get("mesh"), _offset(g), g.get("contype", "1") != "0" or g.get("conaffinity", "1") != "0"))
            self.index[b.name] = len(self.bodies); self.bodies.append(b)
            me = self.index[b.name]
            for c in el.findall("body"):
                walk(c, me)

        for el in root.find("worldbody").findall("body"):
            walk(el, None)
        self.joints = {b.joint: i for i, b in enumerate(self.bodies) if b.joint}
        s = side
        self.arm_joints = [f"joint{k}_{s}" for k in range(1, 8)]
        # EEF52's 20 finger joints, finger-major (handson/eef52.py hand_indices): finger1 = thumb (cmc_flex, cmc_abd, mcp, ip),
        # fingers 2-5 = index..pinky (mcp_flex, mcp_abd, pip, dip).
        self.hand_joints = [f"{s}_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)]
        assert all(j in self.joints for j in self.arm_joints + self.hand_joints)

    def limits(self, names):
        return (np.array([self.bodies[self.joints[n]].lo for n in names]), np.array([self.bodies[self.joints[n]].hi for n in names]))

    def fk(self, q: dict, upto=None):
        """World transforms of all bodies (or of the chain to `upto` only) for joint values `q` (name -> rad; missing = 0)."""
        if upto is not None:
            chain, i = [], self.index[upto]
            while i is not None:
                chain.append(i); i = self.bodies[i].parent
            order = chain[::-1]
        else:
            order = range(len(self.bodies))
        out = {}
        for i in order:
            b = self.bodies[i]
            M = (out[b.parent] if b.parent is not None else np.eye(4)) @ b.offset
            if b.joint:
                M = M @ T(axis_angle(b.axis, q.get(b.joint, 0.0)))
            out[i] = M
        return {self.bodies[i].name: M for i, M in out.items()}

    def point_jacobian(self, q, body, point_local, joints):
        """3 x len(joints) Jacobian (world) of a point fixed in `body`, for the given joints (others held)."""
        frames = self.fk(q, upto=body); p = frames[body] @ np.append(point_local, 1.0)
        J = np.zeros((3, len(joints)))
        for k, n in enumerate(joints):
            b = self.bodies[self.joints[n]]
            if b.name not in frames:
                continue
            M = frames[b.name]; z = M[:3, :3] @ b.axis
            J[:, k] = np.cross(z, p[:3] - M[:3, 3])
        return p[:3], J

    def frame_jacobian(self, q, body, joints):
        """6 x n world Jacobian (linear at the body origin, then angular) of `body`'s frame."""
        frames = self.fk(q, upto=body); o = frames[body][:3, 3]
        J = np.zeros((6, len(joints)))
        for k, n in enumerate(joints):
            b = self.bodies[self.joints[n]]
            if b.name not in frames:
                continue
            M = frames[b.name]; z = M[:3, :3] @ b.axis
            J[:3, k] = np.cross(z, o - M[:3, 3]); J[3:, k] = z
        return frames[body], J


@lru_cache(maxsize=None)
def robot(side) -> Robot:
    return Robot(side)


def read_stl(path):
    """Triangles (n, 3, 3) of a binary or ASCII STL."""
    data = Path(path).read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        v = [list(map(float, l.split()[1:4])) for l in data.decode(errors="ignore").splitlines() if l.strip().startswith("vertex")]
        return np.array(v).reshape(-1, 3, 3)
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(float)


def mesh_vertices(rb: Robot, body, collides=True):
    """All vertices of a body's (collision) meshes in the body frame."""
    out = []
    for mesh, M, col in rb.bodies[rb.index[body]].geoms:
        if collides and not col:
            continue
        tri = read_stl(XMLS / rb.meshes[mesh]).reshape(-1, 3)
        out.append(tri @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(out) if out else np.zeros((0, 3))
