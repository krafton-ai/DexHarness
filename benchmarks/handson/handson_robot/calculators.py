"""Bindings for the shared DexHarness host, one isolated process per episode.

World = fixed base. Only the internal rectangular-load solver uses an identity
body transform. No synthetic joints, poses or forces enter observations.
"""

import json

import numpy as np

from . import wuji1 as W
from .adapter import ANGLE_RANGES_DEG, angle_deg, matrix_from_turn
from .arm_planner import IK, MOVE_M, PINK_ROT_WEIGHT, SETTLE, TURN_DEG, arm_plan, residual
from .geometry import ARM, BAR_SEAT, PADS, REACH, SHAPES
from .policy import project
from .wuji1 import WORKSPACE


def ray(cam, u, v):
    """Invert Brown-Conrady distortion in normalized image space."""
    a = (u - cam["cx"]) / cam["fx"]
    b = (v - cam["cy"]) / cam["fy"]
    x, y = a, b
    if "dist" in cam:
        k1, k2, p1, p2, k3 = cam["dist"]
        for _ in range(12):
            r2 = x * x + y * y
            radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
            x, y = (a - dx) / radial, (b - dy) / radial
    # Invert the serialized (rounded) camera matrix used for projection.
    vec = np.linalg.solve(np.asarray(cam["R"]).T, [x, y, 1.0])
    return vec / np.linalg.norm(vec)


def reachable(hand, goal, axes):
    R = axes @ W.R0
    p = goal - R @ W.GRASP_LOCAL[hand]
    return residual(*IK.reach(hand, None, p, R, rw=PINK_ROT_WEIGHT, iters=90, restarts=4))


def plan(
    state,
    hand,
    x,
    y,
    z,
    frame,
    point=None,
    velocity=None,
    pitch_deg=None,
    roll_deg=None,
    yaw_deg=None,
    shape=None,
    bar_thickness=None,
):
    if hand not in W.HANDS or frame != "world":
        raise ValueError("Choose left or right and the fixed world frame")
    if shape is not None and shape not in SHAPES[hand]:
        raise ValueError("Unknown hand shape")

    def vec(arg):
        a = np.asarray(arg, dtype=float)
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError("Expected three finite coordinates")
        return a

    old = vec([state[f"{hand}_{k}"] for k in "xyz"])
    before = vec([state[f"{hand}_{k}"] for k in ANGLE_RANGES_DEG])
    angles = vec([v if v is not None else b for v, b in zip((pitch_deg, roll_deg, yaw_deg), before)])
    if any(not lo <= v <= hi for v, (lo, hi) in zip(angles, ANGLE_RANGES_DEG.values())):
        raise ValueError("Hand angle out of bounds")
    start, end = matrix_from_turn(*before), matrix_from_turn(*angles)
    contact = np.zeros(3) if point is None else start.T @ (vec(point) - old)
    if bar_thickness is not None:
        if point is not None or not 0 < bar_thickness < 1:
            raise ValueError("Supply a point or a positive bar thickness below 1 m")
        contact = BAR_SEAT * [1, 1 if hand == "right" else -1, 1] - np.array([1, 0, 1]) * bar_thickness / 2
    pads = {} if shape is None else dict(zip(PADS, SHAPES[hand][shape]))
    distance = max(
        (np.linalg.norm(start.T @ (vec(state[f"{hand}_{f}_tip"]) - old) - offset) for f, offset in pads.items()),
        default=0.0,
    )
    finger = distance / 0.0025 * (1.6 if shape == "grip" else 1.0)
    drift = np.zeros(3) if velocity is None else vec(velocity) / 30.0
    moving = bool(drift.any())
    wait = np.arange(601 if moving else 1)
    targets = vec([x, y, z]) + drift * wait[:, None]
    goals = targets - end @ contact
    shoulder, wrist = ARM[hand]
    dist = np.linalg.norm(goals + end @ wrist - shoulder, axis=1)
    parts = np.stack(
        [
            np.linalg.norm(goals - old, axis=1) / MOVE_M,
            np.full(len(wait), angle_deg(start, end) / TURN_DEG),
            np.full(len(wait), finger),
        ],
        axis=1,
    )
    needs = np.ceil(parts.max(axis=1) - 1e-6) + SETTLE
    lo, hi = WORKSPACE
    feasible = ((goals >= lo) & (goals <= hi)).all(axis=1) & (dist >= REACH[0]) & (dist <= REACH[1])
    candidates = np.flatnonzero(feasible & ((wait >= needs) if moving else True))
    if moving and not len(candidates):
        return {
            "reach": {"ok": False},
            "meet_in_steps": None,
            "hint": "No intercept in the next 600 control steps within the wrist envelope and speed limits.",
        }
    i = int(candidates[0]) if moving else 0
    g = goals[i]
    inside = bool(((g >= lo) & (g <= hi)).all())
    arm = state.get("_arm_planning", {}).get(hand)
    assigned = arm.get("assigned") if arm is not None else None
    reach, tracking = arm_plan(hand, g, end, arm if inside else None)
    reach["wrist_to_shoulder_m"] = round(float(dist[i]), 4)
    fields = {f"{hand}_{k}": round(float(v), 5) for k, v in zip(("x", "y", "z", *ANGLE_RANGES_DEG), [*g, *angles])}
    fields.update(
        {f"{hand}_{f}_{k}": round(float(v), 5) for f, o in pads.items() for k, v in zip("xyz", g + end @ o)}
    )
    out = {
        "goal": fields,
        "steps_needed": int(needs[i]),
        "slowest": ("hand travel", "hand turn", "fingers")[parts[i].argmax()],
        "reach": reach,
        "tracking": tracking,
        "arm_assigned": assigned,
        "point_at_end_world_m": targets[i].round(5).tolist(),
        "hand_forward_world": end[:, 0].round(4).tolist(),
    }
    if not inside:
        reach["ok"] = False
        out["hint"] = "Outside the allowed hand bounds."
    elif assigned is False:
        out["hint"] = "This arm is not assigned for control. Use an assigned arm."
    elif not reach["ok"]:
        out["hint"] = "No endpoint solution found within tolerance. Try a different orientation."
    elif tracking is not None and tracking["ideal_ramp_miss"]:
        out["hint"] = (
            "The endpoint has a solution but the arm may miss it from here. "
            "Try a different wrist angle or a short waypoint, then check the measured pose."
        )
    elif tracking is not None and tracking["joint_limit"]:
        out["hint"] = "The ideal ramp touches a joint limit. Check the measured pose before continuing."
    if moving:
        missed = tracking is not None and tracking["ideal_ramp_miss"]
        out["meet_in_steps"] = i if reach["ok"] and assigned is not False and not missed else None
    loads = (state.get("pad_force_N") or {}).get(hand)
    if point is not None and loads:
        out["loaded_pads"] = {k: round(float(v), 1) for k, v in loads.items() if v > 0.1}
        if len(set(out["loaded_pads"]) - {"thumb"}) < 2:
            out["grip_hint"] = (
                "Fewer than two fingers press besides the thumb. Check that the feature follows the hand."
            )
    return out


def result(value):
    return [{"type": "input_text", "text": json.dumps(value, allow_nan=False)}]


def install(host):
    """Keep the original memory, crop, pixel sensitivity, footprint and stroke solvers."""
    host._ray = ray
    host.SHOULDER, host.WRIST = ARM["left"]
    host.ARM_RANGE = REACH
    host.HAND_BOX = tuple(zip(*WORKSPACE))
    host.HAND_SHAPES = SHAPES["right"]

    # Paired strokes use a conservative 9 cm clearance for an 8 cm palm.
    # Retain its world-aligned support and margin calculations.
    class HandsOnMemory(host.Memory):
        def _project_point(self, x, y, z):
            out = {}
            for name, c in self.cameras.items():
                depth = (np.asarray(c["R"]).T @ (np.array([x, y, z]) - c["t"]))[2]
                if depth <= 0.001:
                    out[name] = "behind the camera"
                    continue
                u, v, _ = project(c, [x, y, z])
                out[name] = dict(
                    u=round(u, 5),
                    v=round(v, 5),
                    depth_m=round(float(depth), 5),
                    in_image=bool(0 <= u <= 1 and 0 <= v <= 1),
                )
            return result(out)

        def _triangulate(self, camera_a, u_a, v_a, camera_b, u_b, v_b):
            if camera_a == camera_b:
                raise ValueError("Select two distinct views")
            a, b = self.cameras[camera_a], self.cameras[camera_b]
            uv = host._tip_numbers([u_a, v_a, u_b, v_b], 4, "pixels", True)
            p = host._midpoint(a, b, list(uv))
            if p is None:
                raise ValueError("Parallel rays or a point behind the camera")
            r, t = ray(a, u_a, v_a), ray(b, u_b, v_b)
            normal = np.cross(r, t)
            gap = abs(normal @ (np.array(a["t"]) - b["t"])) / np.linalg.norm(normal)
            sizes = (*self.images[camera_a].size, *self.images[camera_b].size)
            return result(
                dict(
                    point=np.round(p, 5).tolist(),
                    ray_gap_m=round(float(gap), 5),
                    pixel_sensitivity_m=host.pixel_sensitivity(a, b, list(uv), sizes),
                )
            )

        def _plan_hand(self, **kw):
            return result(plan(self.state, **kw))

        def _plan_tip(self, **kw):
            measured = self.state
            self.state = dict(
                measured, torso_frame_in_base=dict(roll_deg=0, pitch_deg=0, yaw_deg=0, origin_m=[0, 0, 0])
            )
            try:
                data = json.loads(super()._plan_tip(**kw)[0]["text"])
            finally:
                self.state = measured
            if "pair_skipped" in data:
                data["pair_skipped"] = data["pair_skipped"].replace(
                    "Change body pose and measure again.", "Reposition the load and measure again."
                )
            pose = {}
            for step in data.get("open_hands_fixed_body", []):
                pose.update(step["goal"])
                for hand in W.HANDS:
                    goal = np.array([pose[f"{hand}_{k}"] for k in "xyz"])
                    axes = matrix_from_turn(*(pose[f"{hand}_{k}"] for k in ANGLE_RANGES_DEG))
                    if not reachable(hand, goal, axes)["ok"]:
                        for k in (
                            "open_hands_fixed_body",
                            "rising_hand",
                            "if_nearly_upright_add_to_measured_xyz",
                            "check",
                        ):
                            data.pop(k, None)
                        data["pair_skipped"] = f"No verified ROKAE reach for {hand} during {step['phase']}."
                        return result(data)
            return result(data)

    host.Memory = HandsOnMemory
    for tool in host.EXTRA_SPECS:
        name = tool["name"]
        schema = tool["inputSchema"]
        props = schema["properties"]
        if name == "plan_hand":
            for k in list(props):
                if k.startswith("torso_"):
                    del props[k]
            props["frame"]["enum"] = ["world"]
            props["point"]["description"] = (
                "Current world coordinates of a feature that moves rigidly with the hand."
            )
            props["velocity"]["description"] = "Target velocity in world metres per second."
            props["shape"]["description"] = (
                "Optional pad targets. open, open_narrow, pinch_ready, pinch or grip around a bar."
            )
            tool["description"] = (
                "Plan a grasp point, held feature or bar centre in world metres. Skip an arm if arm_assigned is false. "
                "steps_needed estimates motion at speed limits. For velocity, check the earliest wrist-envelope intercept within 600 steps. "
                "reach.ok checks endpoint IK only. tracking flags joint limits and final palm error on an ideal ramp "
                "from current joints (5 mm and 2 degrees). It is null if unavailable. No contact, lag or dynamics "
                "prediction. Check the measured pose after each command."
            )
        elif name == "project_point":
            tool["description"] = (
                "Project a world point in metres into each current view with lens calibration. Check occlusion separately."
            )
        elif name == "triangulate":
            tool["description"] = (
                "Select the same feature in two current views using normalized full-image coordinates. "
                "point is in world metres. Check ray_gap_m and pixel_sensitivity_m for uncertainty. Calibration is nominal."
            )
        elif name == "plan_tip":
            tool["description"] = tool["description"].replace(
                "Base metres except hand goals in current torso.",
                "All positions use world metres. Base and world coincide.",
            )
