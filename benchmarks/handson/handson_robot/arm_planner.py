"""Kinematic checks for HandsOn plan_hand. No scene, object or outcome inputs."""

import math
import warnings

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import wuji1 as W

IK = W.ArmIK()
PINK_ROT_WEIGHT = 0.125  # One radian counts as 1/8 m, as in the DexBench reach report.
MOVE_M = 0.30 / 30
TURN_DEG = 90.0 / 30
SETTLE = 4
POS_M = 0.005
ANG_RAD = math.radians(2)


def residual(miss, turn):
    return {
        "ok": bool(miss <= POS_M and turn <= ANG_RAD),
        "position_error_m": round(float(miss), 4),
        "angle_error_deg": round(math.degrees(turn), 2),
    }


def pose_error(M, p, R):
    return np.linalg.norm(p - M[:3, 3]), Rotation.from_matrix(R @ M[:3, :3].T).magnitude()


def controller_step(hand, q, p, R):
    """One HandsOn PhysX pose DLS command given measured arm joints."""
    rb = IK.rb[hand]
    M, J = rb.frame_jacobian(dict(zip(rb.arm_joints, q)), hand + "_palm_link", rb.arm_joints)
    # The installed Isaac Lab 2 PhysX Jacobian is at the palm's centre of mass.
    # The commanded pose and the controller's position error use the link origin.
    J[:3] += np.cross(J[3:].T, M[:3, :3] @ rb.palm_com).T
    e = np.r_[p - M[:3, 3], Rotation.from_matrix(R @ M[:3, :3].T).as_rotvec()]
    target = q + J.T @ np.linalg.solve(J @ J.T + 0.04**2 * np.eye(6), e)
    clipped = np.clip(target, *IK.lim[hand])
    return clipped, bool(np.any(clipped != target))


def preview(hand, arm, goal, R):
    """Run the grasp-point ramp assuming each joint target is immediately achieved."""
    q = np.asarray(arm["q"], float)
    xyz, start = np.asarray(arm["xyz"]), np.asarray(arm["R"])
    delta = goal - xyz
    rotation = Rotation.from_matrix(R @ start.T).as_rotvec()
    travel = np.linalg.norm(delta) / MOVE_M
    turns = np.degrees(np.linalg.norm(rotation)) / TURN_DEG
    steps = math.ceil(max(travel, turns) - 1e-6) + SETTLE
    limited = False
    for k in range(1, steps + 1):
        point = xyz + delta * (k / max(travel, k))
        turn = Rotation.from_rotvec(rotation * (k / max(turns, k))).as_matrix() @ start
        q, hit = controller_step(hand, q, point - turn @ W.GRASP_LOCAL[hand], turn)
        limited |= hit
    return q, limited, steps


def _bounded_ik(hand, p, R, starts):
    """Solve close to joint limits without clipping an unconstrained update.

    The rotation matrix chord is scaled to one at the angular tolerance.
    Always remeasure the final angle and position by forward kinematics.
    """
    rb = IK.rb[hand]
    bounds = IK.lim[hand]
    weight = 2 * math.sqrt(2) * math.sin(ANG_RAD / 2)

    def error(q):
        M = IK.pose(hand, q)
        return np.r_[(M[:3, 3] - p) / POS_M, ((M[:3, :3] - R) / weight).ravel()]

    def jac(q):
        M, J = rb.frame_jacobian(dict(zip(rb.arm_joints, q)), hand + "_palm_link", rb.arm_joints)
        # Each column of the rotation matrix moves as omega cross column.
        dR = np.cross(J[3:].T[:, None, :], M[:3, :3].T).transpose(2, 1, 0)
        return np.vstack((J[:3] / POS_M, dR.reshape(9, -1) / weight))

    for seed in starts:
        res = least_squares(error, seed, jac=jac, bounds=bounds, max_nfev=65)
        yield pose_error(IK.pose(hand, res.x), p, R)


def _elbow_seeds(hand, p, R):
    """ROKAE AR5 branches for a fixed wrist centre. Confirm every seed by FK.

    At zero the axes are ZYZ (shoulder), Y (elbow) and ZYX (wrist).
    The third shoulder axis is collinear with the upper arm up to its
    small X offset. All three wrist axes intersect at the same point.
    """
    rb = IK.rb[hand]
    frames = rb.fk({}, upto=hand + "_palm_link")
    shoulder, elbow, wrist = (frames[f"link{i}_{hand}"] for i in (2, 4, 7))
    palm = frames[hand + "_palm_link"]
    base = shoulder[:3, :3]
    upper = base.T @ (elbow[:3, 3] - shoulder[:3, 3])
    lower = base.T @ (wrist[:3, 3] - elbow[:3, 3])
    turn = R @ palm[:3, :3].T
    centre = p - turn @ (palm[:3, 3] - wrist[:3, 3])
    target = base.T @ (centre - shoulder[:3, 3])
    distance = np.linalg.norm(target)
    if distance < 1e-8:
        return
    lo, hi = IK.lim[hand]
    # Solve |upper + Ry(q4) lower| = distance, accounting for both link offsets.
    cosine = (distance**2 - upper @ upper - lower @ lower) / (
        2 * np.linalg.norm(upper) * np.linalg.norm(lower))
    offset = math.atan2(np.cross(lower, upper)[1], upper @ lower)
    bend = math.acos(np.clip(cosine, -1, 1))
    axis = target / distance
    swivel = Rotation.from_rotvec(np.linspace(-math.pi, math.pi, 720, endpoint=False)[:, None] * axis)
    desired = base.T @ turn @ base
    for q4 in (offset + bend, offset - bend):
        if not lo[3] - 1e-10 <= q4 <= hi[3] + 1e-10:
            continue
        q4 = np.clip(q4, lo[3], hi[3])
        flex = Rotation.from_euler("Y", q4)
        align, _ = Rotation.align_vectors(target, upper + flex.apply(lower))
        shoulders = (swivel * align).as_matrix()
        wrists = (shoulders @ flex.as_matrix()).transpose(0, 2, 1) @ desired
        # A singular Euler decomposition still gives a candidate, checked below.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
            a = Rotation.from_matrix(shoulders).as_euler("ZYZ")
            b = Rotation.from_matrix(wrists).as_euler("ZYX")
        # Both signs of shoulder flexion represent the same orientation.
        alternate = a * [1, -1, 1] + [math.pi, 0, math.pi]
        for branch in (a, (alternate + math.pi) % (2 * math.pi) - math.pi):
            q = np.column_stack((branch, np.full(len(branch), q4), b))
            margin = np.minimum(q - lo, hi - q).min(axis=1)
            yield np.clip(q[margin.argmax()], lo, hi)


def endpoint(hand, p, R, q):
    """Prefer the measured branch, then deterministic alternatives for the same pose."""
    lo, hi = IK.lim[hand]
    sign = 1 if hand == "right" else -1
    home = np.array([-sign, 1, sign, 1, -sign, 0, 0]) * (math.pi / 2)
    seeds = [home] if q is None else [q, home]

    def candidates():
        for seed in seeds:
            solution, _, _ = IK._solve(hand, seed, p, R, PINK_ROT_WEIGHT, 90)
            yield pose_error(IK.pose(hand, solution), p, R)
        # Retain the midpoint and deterministic restarts on alternate branches.
        rng = np.random.default_rng(7)
        starts = [(lo + hi) / 2, *rng.uniform(lo, hi, size=(12, 7))]
        yield from _bounded_ik(hand, p, R, starts)
        # The numerical starts can miss a narrow feasible elbow interval.
        extra = list(_elbow_seeds(hand, p, R))
        for candidate in extra:
            yield pose_error(IK.pose(hand, candidate), p, R)
        yield from _bounded_ik(hand, p, R, extra)

    best, answer = math.inf, None
    for miss, turn in candidates():
        score = max(miss / POS_M, turn / ANG_RAD)
        if score < best:
            best = score
            answer = residual(miss, turn)
            if answer["ok"]:
                break
    if answer is None:
        raise ValueError("No finite arm pose residual")
    return answer


def arm_plan(hand, goal, axes, arm):
    R = axes @ W.R0
    p = goal - R @ W.GRASP_LOCAL[hand]
    tracking = None
    if arm is not None and arm.get("assigned") is not False:
        q, limited, steps = preview(hand, arm, goal, R)
        error = residual(*pose_error(IK.pose(hand, q), p, R))
        # An ideal ramp can miss a bad branch, but cannot certify a physical move.
        tracking = dict(ideal_ramp_miss=not error["ok"], joint_limit=limited, arm_steps=steps,
                        position_error_m=error["position_error_m"], angle_error_deg=error["angle_error_deg"])
        if error["ok"]:
            return error, tracking
    return endpoint(hand, p, R, arm["q"] if arm is not None else None), tracking
