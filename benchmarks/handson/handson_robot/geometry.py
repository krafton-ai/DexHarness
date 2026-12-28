"""ROKAE / Wuji 1 geometry used by both the prompt and the host calculators."""

import numpy as np

from . import wuji1 as w

# Bend the outer joints for a hook. The pinch pair was solved against a common
# point near the first links, then recomputed below for each hand's own MJCF.
POSTURES = {
    "open": ([0.05, 0, 0, 0], [0, 0, 0, 0]),
    "open_narrow": ([1.59, -0.13, -0.45, -0.46], [0, 0, 0, 0]),
    "pinch_ready": ([0.72, 0.16, 0.12, 0.2], [0.08, 0, 0.09, 0.08]),
    "pinch": ([0.98175, 0.38723, 0.22160, 0.39442], [0.52378, 0.15027, 1.08313, 0.94255]),
    "grip": ([0.6974, 0.34016, 0.60688, 0.9102], [0, 0, 1.54, 1.54]),
}
PADS = w.FINGERS
BAR_SEAT = np.array([-0.026, -0.016, 0.026])


def joints(side, shape):
    thumb, index = POSTURES[shape]
    middle = index if shape != "pinch" else [0.5, 0, 1.08, 0.94]
    q = np.array(thumb + index + middle * 3, dtype=float)
    if side == "left":
        q[5::4] *= -1
    return np.clip(q, *w.IK.rb[side].limits(w.IK.rb[side].hand_joints))


def offsets(side, q):
    tips = w.IK.tips(side, q)
    return np.array([w.R0 @ (tips[f] - w.GRASP_LOCAL[side]) for f in PADS])


SHAPES = {side: {name: offsets(side, joints(side, name)) for name in POSTURES} for side in w.HANDS}


def arm_geometry(side):
    f = w.IK.rb[side].fk({})
    p = f[side + "_palm_link"]
    shoulder = f["link2_" + side][:3, 3]
    wrist = f["link7_" + side][:3, 3]
    return shoulder, w.R0 @ (p[:3, :3].T @ (wrist - p[:3, 3]) - w.GRASP_LOCAL[side])


ARM = {s: arm_geometry(s) for s in w.HANDS}
# Nominal straight upper arm and forearm lengths are .332 and .278 m.
# This envelope is a cheap prefilter only. Test joint limits by IK afterwards.
REACH = (0.05, 0.611)


def geometry_text():
    side = "right"
    rows = []
    for name, points in [
        ("open", SHAPES[side]["open"]),
        ("closed", offsets(side, w.EIGENGRASP[side])),
        ("hook", SHAPES[side]["grip"]),
    ]:
        rows.append(
            "- From grasp point, "
            + name
            + ": "
            + " ".join("(" + ",".join(f"{v:+.3f}" for v in p) + ")" for p in points)
        )
    return "\n".join(rows)
