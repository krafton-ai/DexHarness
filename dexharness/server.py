"""DexHarness serves the control loop and a shared, model-readable skill library.
The client appends the common index and records the exact developer message. Each server pins
a single manifest and checks the client revision at episode start. Skill lookups use the same
in-turn dispatch and trace format as the geometric tools. Each episode has a fresh conversation.

Listens on 127.0.0.1 with a token. POST /start, /act, /result, /close.
"""
import base64, hmac, io, json, math, os, secrets, sys, threading, time, traceback, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
from archive import MAX_IMAGE_BYTES, MAX_NOTES_BYTES, MAX_RECALL_IMAGES, EpisodeMemory, MemoryToolError, memory_tool_specs  # noqa: E402
from model_api import Model  # noqa: E402
from signin import SignIn  # noqa: E402
from skill_library import SkillLibrary  # noqa: E402
from turns import Record, Session  # noqa: E402

SKILLS = SkillLibrary(HERE / "skills")
ROOT = Path(os.environ["HARNESS_ROOT"]).resolve(); TOKEN = Path(os.environ["HARNESS_TOKEN_FILE"]).read_text().strip()
if not TOKEN:
    raise ValueError("Missing host token")
MAX_BODY = 96 * 1024 * 1024
MODEL, EFFORT = os.environ["HARNESS_MODEL"], os.environ["HARNESS_EFFORT"]
SUMMARY = os.environ.get("HARNESS_SUMMARY", "detailed")
EXTRA = {
    "read_skill": ("Read guidance by its exact name in Available skills.", {"name": {"type": "string"}}),
    "crop": ("Inspect a small feature in a current image. Give a normalized full-image box, u right and v down. Each side must span at "
             "least 8 original pixels. Use the returned box to convert crop points to full-image coordinates.",
             {"camera": {"type": "string"}, "u0": {"type": "number"}, "v0": {"type": "number"}, "u1": {"type": "number"}, "v1": {"type": "number"}}),
    "project_point": ("Project a torso-frame point in metres into all current views. depth_m is the point's camera depth. in_image checks "
                      "bounds only. Occlusion and intervening surfaces are unknown.",
                      {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}),
    "triangulate": ("Select the same feature in two distinct current full images using normalized u,v. point is in torso metres. A ray_gap_m "
                    "over 0.02 suggests a mismatch. When available, pixel_sensitivity_m is the largest 3D shift from changing one coordinate by "
                    "one original pixel. Null indicates unstable geometry. Calibration bias and matching errors can exceed this value. "
                    "point_base_m uses the measured torso pose.",
                    {"camera_a": {"type": "string"}, "u_a": {"type": "number"}, "v_a": {"type": "number"},
                     "camera_b": {"type": "string"}, "u_b": {"type": "number"}, "v_b": {"type": "number"}}),
    "plan_tip": ("Before changing the resting face of a rigid rectangular solid, measure it from one current view. Compare the space "
                 "for tipping in each direction. Supply toward_xy to also get the rising side, pivot, balance angle and, when both arms "
                 "can reach opposite sides of a broad load, open-hand goals for a quarter turn with little travel. The load must be "
                 "level on a horizontal plane. Base metres except hand goals in current torso. No collision or friction prediction.",
                 {"camera": {"type": "string"},
                  "top_uv": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 8, "maxItems": 8,
                             "description": "[u0,v0,u1,v1,u2,v2,u3,v3] around the four corners of the level TOP in order, full image 0..1."},
                  "support_z": {"type": "number", "description": "Height of the resting surface above the floor, m."},
                  "bottom_uv": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 2, "maxItems": 2,
                                "description": "[u,v] of the bottom corner vertically below TOP CORNER 0 in that image. Give this or height_m."},
                  "height_m": {"type": "number", "description": "Measured thickness from support to top, m, if the bottom corner is hidden."},
                  "support_xy": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                                 "description": "Clear stationary area in base m [x_min,x_max,y_min,y_max]. Use visible inner edges, excluding gaps and moving surfaces. Gives margins and any needed shift."},
                  "toward_xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                                "description": "Approximate [dx,dy] direction to roll in BASE, toward the side that will land. The opposite side comes up. Omit to compare only."}}),
    # where must the hand go so that one point ends up there, does the arm reach it, how long does it take
    "plan_hand": ("Turn a wanted place for one point into goal fields to copy into execute_goal. x,y,z is where the point should end up, in metres in "
                  "the given frame (torso: as measured now, base: fixed to the floor). The point is the hand's grasp point unless bar_thickness or point names "
                  "another one that moves with the hand. Returns the hand goal in the torso frame it will have after the planned body motion, whether the arm "
                  "reaches it, and steps_needed, the steps this move takes at the speed limits. Without torso joints it picks the body pose that gets there soonest: "
                  "a turn (torso_5) and, for a moving target or one out of reach, also a shift of the upright chest forward (torso_1 to torso_3). "
                  "With torso joints it adds better_body when another pose gets there much sooner or the given one does not reach. "
                  "With velocity it returns the earliest place the hand can meet a moving point and meet_in_steps, the steps from now until then. "
                  "With point it lists loaded_pads, the pads of this hand that press on something now, in N. "
                  "Collisions are not checked.",
                  {"hand": {"type": "string", "enum": ["left", "right"]}, "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"},
                   "frame": {"type": "string", "enum": ["torso", "base"]},
                   "point": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": "Optional. A feature that moves "
                             "rigidly with this hand, where it is now in torso metres, such as the lip, tip or lower corner of a held object."},
                   "bar_thickness": {"type": "number", "description": "Optional. For a bar, handle, grip or shaft that the fingers will close around: its thickness in metres as "
                             "you measured it. x,y,z is then its middle, and the goal lays it across the first links of the four fingers, where closing fingers trap it."},
                   "velocity": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": "Optional. Velocity of the "
                                "target in the base frame, m/s. x,y,z is then its place now."},
                   "pitch_deg": {"type": "number", "description": "Optional hand angle at the end, as in execute_goal. Omitted angles stay as measured."},
                   "roll_deg": {"type": "number", "description": "Optional, as pitch_deg."}, "yaw_deg": {"type": "number", "description": "Optional, as pitch_deg."},
                   "shape": {"type": "string", "enum": ["open", "open_narrow", "pinch_ready", "pinch", "grip"], "description": "Optional. Adds the five pad targets. open: fingers spread, "
                             "thumb out to the side. open_narrow: fingers side by side, thumb pointing out of the palm, for a bar with little free length where a spread thumb would meet what stands beside "
                             "it. pinch_ready and pinch: thumb and index close from two sides onto one place 3 cm from the grasp point on the palm side, so that they squeeze even something thin, the other fingers "
                             "beside them. grip: the fingers fold around a bar as far as they go, the thumb comes in behind it. For a hold command pinch or grip itself: the object stops the fingers and "
                             "they keep pressing."},
                   **{f"torso_{i}": {"type": "number", "description": "Optional. The torso joint you will command, rad." + (" Omit to let the tool "
                      "choose." if i in (1, 2, 3, 5) else " An omitted joint goes on to its last target.")} for i in range(6)}}),
}
OPTIONAL = {"plan_hand": {"point", "bar_thickness", "velocity", "pitch_deg", "roll_deg", "yaw_deg", "shape", *(f"torso_{i}" for i in range(6))},
            "plan_tip": {"bottom_uv", "height_m", "support_xy", "toward_xy"}}
EXTRA_SPECS = [{"type": "function", "name": n, "description": d,
                "inputSchema": {"type": "object", "properties": p, "required": [k for k in p if k not in OPTIONAL.get(n, ())],
                                "additionalProperties": False}} for n, (d, p) in EXTRA.items()]
#: Supply the memory tool descriptions at server startup.
MEMORY_TEXT = {
    "memory_list_observations": "List episode observation IDs and image metadata. Use before recalling a specific view.",
    "memory_get_observation": ("Recall a saved observation and selected images. Its calibration and time belong to that observation. "
                               f"Select indices if there are over {MAX_RECALL_IMAGES} images."),
    "memory_read_history": "Inspect recent calls, validation and host results. Check executed_steps and state_after to distinguish a proposal from execution.",
    "memory_read_notes": "Read this episode's notes. Recheck any stale target location against the latest views.",
    "memory_write_notes": (f"Replace all episode notes with nonempty text up to {MAX_NOTES_BYTES} UTF-8 bytes. Keep prior facts still needed. "
                           "Label estimates by observation and frame."),
}
MEMORY_SPECS = [{**t, "description": MEMORY_TEXT[t["name"]]} for t in memory_tool_specs()]
assert [t["name"] for t in MEMORY_SPECS] == list(MEMORY_TEXT), "the memory tools are not the five the descriptions are for"


def _ray(camera, u, v):
    """The unit sight line of a normalized pixel, in the frame of the calibration."""
    pixel = ((u - camera["cx"]) / camera["fx"], (v - camera["cy"]) / camera["fy"], 1)
    direction = [sum(a * b for a, b in zip(row, pixel)) for row in camera["R"]]
    norm = math.hypot(*direction)
    return [x / norm for x in direction]


def _midpoint(a, b, uv):
    """The midpoint of the closest points of two sight lines; None when they are near-parallel or meet behind a camera."""
    dot = lambda x, y: sum(p * q for p, q in zip(x, y))
    left, right = _ray(a, uv[0], uv[1]), _ray(b, uv[2], uv[3])
    baseline = [y - x for x, y in zip(a["t"], b["t"])]
    cosine = dot(left, right)
    denom = 1.0 - cosine * cosine
    if denom <= 1e-10:
        return None
    s = (dot(left, baseline) - cosine * dot(right, baseline)) / denom
    t = (cosine * dot(left, baseline) - dot(right, baseline)) / denom
    if min(s, t) <= 0:
        return None
    return [(a["t"][i] + s * left[i] + b["t"][i] + t * right[i]) / 2 for i in range(3)]


def pixel_sensitivity(a, b, uv, sizes):
    """The largest shift of the midpoint when one of the four coordinates moves by
    one pixel of its own image, either way (`sizes`: width, height of image a, then of image b); None where a midpoint is None."""
    centre = _midpoint(a, b, uv)
    if centre is None:
        return None
    shifts = []
    for index, size in enumerate(sizes):
        for sign in (-1, 1):
            shifted = list(uv)
            shifted[index] += sign / size
            point = _midpoint(a, b, shifted)
            if point is None:
                return None
            shifts.append(math.dist(centre, point))
    return round(max(shifts), 6)


def _turn(vector, axis, degrees):
    """The vector turned about one fixed axis (0 x, 1 y, 2 z) by `degrees`."""
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    result = list(vector)
    result[i] = c * vector[i] - s * vector[j]
    result[j] = s * vector[i] + c * vector[j]
    return result


def base_point(point, frame):
    """A torso-frame point in the base frame, from the measured torso_frame_in_base (XYZ
    Euler angles: roll about x, then pitch about y, then yaw about z, then its origin), 5 places."""
    p = _turn(point, 0, frame["roll_deg"])
    p = _turn(p, 1, frame["pitch_deg"])
    p = _turn(p, 2, frame["yaw_deg"])
    return [round(x + y, 5) for x, y in zip(p, frame["origin_m"])]


#: plan_hand: the robot's own lengths in metres. TORSO_LINKS: floor to the first bend, the two leg links, the last bend to link_torso_5. SHOULDER: the
#: left one in the torso frame (y mirrored for the right). WRIST: the wrist centre seen from the grasp point along the hand's own axes (forward, left,
#: back of the hand; left hand, y mirrored for the right). ARM_RANGE: the wrist's distance from the shoulder that the elbow allows. All fitted to
#: measured joint angles and poses (within 0.1 mm).
TORSO_LINKS, SHOULDER, WRIST, ARM_RANGE = (0.2965, 0.35, 0.35, 0.3094), (0.0, 0.22, 0.0801), (-0.2766, 0.018, 0.027), (0.20, 0.532)
#: the speed limits per control step at 30 Hz: 0.30 m/s and 90 deg/s for the grasp point, 0.75 rad/s for body joints; a pad crosses its full travel
#: in about 1.5 s; SETTLE: the steps a move takes to come to rest after its last full-speed step
STEP_M, STEP_DEG, STEP_BODY, STEP_PAD, SETTLE = 0.01, 3.0, 0.025, 0.0025, 4
HAND_BOX = ((-0.1, 0.95), (-0.95, 0.95), (-0.65, 0.5))
#: pad centres from the grasp point along the hand's own axes (forward, toward the thumb side, back of the hand), thumb to pinky. open is the prompt's table. The others
#: follow from the finger joints alone, all four fingers bent alike and not spread. pinch: the outer joints at half of their range and the knuckles at a quarter, where the thumb pad just
#: reaches the index pad, so that both aim at one place and squeeze even something thin (the thumb closes across the palm, the fingers toward the wrist: pads aimed past each other slide by).
#: pinch_ready: the fingers at 5 %, the thumb's base joints opened by 17 and 6 degrees, so that it waits beside the fingers' way. grip: the outer two joints at their limits with nearly
#: straight knuckles, so that the pads fold back onto the first links or press on what lies between, the thumb bent in behind it. open_narrow: each finger pad straight ahead of its
#: knuckle and the thumb square out of the palm near the wrist, the least width the open hand can take. BAR_SEAT: where the same geometry traps a bar while the fingers close from
#: straight. The bar's side toward the fingertips lies 1.5 cm behind the grasp point and its palm side just under the first links, 1.4 cm toward the back of the hand, between
#: middle and ring finger.
PADS = ("thumb", "index", "middle", "ring", "pinky")
BAR_SEAT = (-0.015, -0.022, 0.014)
HAND_SHAPES = {
    "open": ((-.05, .08, 0), (.04, .03, .03), (.05, -.01, .03), (.04, -.04, .03), (.02, -.07, .02)),
    "pinch_ready": ((-0.026, 0.034, -0.032), (0.038, 0.022, 0.013), (0.042, -0.01, 0.019), (0.037, -0.042, 0.015), (0.02, -0.065, 0.009)),
    "pinch": ((-0.018, 0.011, -0.024), (-0.014, 0.011, -0.025), (-0.011, -0.014, -0.019), (-0.019, -0.035, -0.024), (-0.031, -0.051, -0.026)),
    "grip": ((-0.043, 0.008, -0.021), (-0.032, 0.014, 0.015), (-0.028, -0.018, 0.025), (-0.034, -0.037, 0.019), (-0.046, -0.055, 0.015)),
    "open_narrow": ((-0.116, 0.022, -0.073), (0.039, 0.01, 0.016), (0.042, -0.011, 0.022), (0.037, -0.033, 0.015), (0.02, -0.052, 0.009)),
}


def _rot(axis, rad):
    c, s = math.cos(rad), math.sin(rad)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    m = np.eye(3)
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


def hand_matrix(pitch, roll, yaw):
    """The hand's axes as columns in the torso frame, in the goal's order: pitch about y, then roll about x, then yaw about z."""
    return _rot(2, math.radians(yaw)) @ _rot(0, math.radians(roll)) @ _rot(1, math.radians(pitch))


#: how far forward of the hips' upright place the chest may go, and the range of torso joints 1 to 3
CHEST_FORWARD, LEG_RANGE = (0.0, 0.05, 0.1, 0.15, 0.2), ((-0.5236, 1.571), (-2.618, 1.571), (-0.7854, 1.571))


def carry_chest(q, forward):
    """Torso joints q with the chest `forward` metres ahead of the hips' upright place, at the height and tilt it has in q; None when the legs cannot."""
    a, b, c = q[1:4]
    up, reach = TORSO_LINKS[1] * (math.cos(a) + math.cos(a + b)), 2 * TORSO_LINKS[1]  # the two leg links are equally long
    far = math.hypot(forward, up)
    if up <= 0 or far > 0.99 * reach:
        return None
    lean, half = math.atan2(forward, up), math.acos(far / reach)
    legs = [lean + half, -2 * half, a + b + c - lean + half]
    return [q[0], *legs, *q[4:]] if all(lo <= v <= hi for v, (lo, hi) in zip(legs, LEG_RANGE)) else None


def torso_pose(q):
    """link_torso_5 in the base frame for six torso joint angles: (3x3 axes, origin)."""
    up = lambda axes, length: axes @ np.array([0.0, 0.0, length])
    axes = _rot(0, q[0]) @ _rot(1, q[1])
    origin = np.array([0.0, 0.0, TORSO_LINKS[0]]) + up(axes, TORSO_LINKS[1])
    axes = axes @ _rot(1, q[2])
    origin = origin + up(axes, TORSO_LINKS[2])
    axes = axes @ _rot(1, q[3]) @ _rot(0, q[4])
    origin = origin + up(axes, TORSO_LINKS[3])
    return axes @ _rot(2, q[5]), origin


def _tip_numbers(x, n, name, normalized=False):
    if not isinstance(x, (list, tuple)) or len(x) != n or any(type(v) not in (int, float) for v in x):
        raise ValueError(f"{name} needs {n} numbers")
    # Keep derived products finite even on malformed calls.
    if any(not (-1e6 < v < 1e6) or normalized and not (0 <= v <= 1) for v in x):
        raise ValueError(f"{name} out of range")
    return np.array(x, float)


def _top_rectangle(cam, size, R, origin, floor, top_uv, bottom_uv, height_m):
    """Intersect a vertical edge and level top with sight lines. Fit perpendicular axes to opposite edge pairs."""
    if (bottom_uv is None) == (height_m is None):
        raise ValueError("give either bottom_uv under the first top corner or height_m")
    uv = _tip_numbers(top_uv, 8, "top_uv", True).reshape(4, 2)
    bottom = None if bottom_uv is None else _tip_numbers(bottom_uv, 2, "bottom_uv", True)
    eye = R @ cam["t"] + origin

    def at(d, z):
        if abs(d[2]) < 1e-6 or (z - eye[2]) * d[2] <= 0:
            raise ValueError("sight line misses the plane, check support height and corners")
        return eye[:2] + d[:2] * ((z - eye[2]) / d[2])

    def project(top, base):
        rays = [R @ _ray(cam, *pt) for pt in top]
        if base is None:
            h, gap = _tip_numbers([height_m], 1, "height_m")[0], 0.
        else:
            foot = at(R @ _ray(cam, *base), floor)
            d = rays[0]
            if d[:2] @ d[:2] < 1e-6:
                raise ValueError("vertical edge seen end-on, use measured height_m")
            t = (foot - eye[:2]) @ d[:2] / (d[:2] @ d[:2])
            h = eye[2] + t * d[2] - floor
            gap = np.linalg.norm(foot - at(d, floor + h))
        if h <= 0 or eye[2] <= floor + h:
            raise ValueError("need positive height with the camera above the top")
        return np.array([at(d, floor + h) for d in rays]), h, gap

    xy, h, gap = project(uv, bottom)
    centre = xy.mean(axis=0)
    a, b, c, d = xy
    u, v = (b - a + c - d) / 2, (d - a + c - b) / 2
    cross = lambda x: np.array([-x[1], x[0]])
    sense = np.sign(cross(u) @ v)
    axis = u - sense * cross(v)
    if sense == 0 or np.linalg.norm(axis) < 1e-8:
        raise ValueError("need four distinct corners in perimeter order")
    axis /= np.linalg.norm(axis)
    along = sense * cross(axis)
    w, length = axis @ u, along @ v
    fit = centre + np.outer([-1, 1, 1, -1], axis * w / 2) + np.outer([-1, -1, 1, 1], along * length / 2)
    miss = max(gap, max(np.linalg.norm(xy - fit, axis=1)))
    if min(w, length) <= 2 * miss:
        raise ValueError("corner errors obscure the short side, check order, level, vertical edge or change view")
    # Worst single-pixel perturbation of any pick, including error in inferred height.
    sensitivity = 0.
    for i in range(8 if bottom is None else 10):
        for sign in (-1, 1):
            t, foot = uv.copy(), None if bottom is None else bottom.copy()
            picks = t.ravel() if i < 8 else foot
            picks[i % 8] += sign / size[i % 2]
            test, height, _ = project(t, foot)
            sensitivity = max(sensitivity, abs(height - h), max(np.linalg.norm(xy - test, axis=1)))
    return centre, h, [(axis, w, length), (along, length, w)], miss, sensitivity


def _tip_vec(x):
    return [round(float(a), 4) for a in x]


def _landing(centre, h, direction, w, length, bounds):
    """Axis-aligned envelopes of the footprints at rest, for two limiting paths of the pivot."""
    span = np.abs(direction[::-1]) * length / 2
    half = span + np.abs(direction) * w / 2
    end = span + np.abs(direction) * h / 2
    travel = direction * (w + h) / 2
    new, twice = centre + travel, centre + 2 * travel
    out = {"roll_toward": _tip_vec(direction), "width_m": round(float(w), 4), "edge_roll_centre_xy": _tip_vec(new)}
    shift = None
    if bounds is not None:
        lo, hi = bounds[:, 0], bounds[:, 1]
        def margin(c, radius):
            return round(float(np.minimum(c - radius - lo, hi - c - radius).min()), 4)
        out.update(centred_margin=margin(centre, end), edge_margin=margin(new, end), two_edge_turns_margin=margin(twice, half))
        # Allow for translation from near zero to a fixed-edge roll, including the original footprint.
        lower = lo - np.minimum(centre - np.maximum(half, end), new - end)
        upper = hi - np.maximum(centre + np.maximum(half, end), new + end)
        if np.any(lower > upper):
            out["room"] = "No position fits both paths. Change direction or support."
        else:
            shift = np.clip(np.zeros(2), lower, upper)
            if np.any(shift):
                out["shift_first_xy_min"] = _tip_vec(shift)
    else:
        out["half_extents_after_xy"] = _tip_vec(end)
    return out, shift


def _tip_strokes(s, R, origin, centre, floor, d, w, length, h):
    """Oppose two open hands. Hold each wrist back while the contacts exchange heights.
    q measures distance from the centre parallel to d, z is above the support.
    The projected centre stays fixed while the lowest edge slides. Contact can migrate.
    """
    palm = 0.09  # palm breadth in the robot's hand geometry
    if h > w:
        return {"pair_skipped": "Taller than wide along this direction. Try driving high on the rising face with the landing area clear."}
    if min(w, length) < palm or h < 2 * HAND_SHAPES["open"][2][2]:
        return {"pair_skipped": "Little room for two open hands or distinct contact heights."}
    drive = np.r_[d, 0.]
    up = np.array([0., 0., 1.])
    middle = np.array(HAND_SHAPES["open"][2])
    # Split the angle from horizontal to a level middle pad, leaving clearance for the tips.
    pitch = math.degrees(math.atan2(middle[2], middle[0])) / 2
    rise = min(palm / 2, h / 3)
    balance = math.atan2(w, h)
    points = []
    def row(name, qr, zr, ql, zl):
        points.append((name, ((qr, zr), (ql, zl))))
    row("outside", -w/2 - palm, rise, w/2 + palm, h - rise)
    row("oppose", -w/2, rise, w/2, h - rise)
    for name, angle, pad in [("lift", balance / 2, rise), ("to_balance", balance, 0.)]:
        co, sn = math.cos(angle), math.sin(angle)
        row(name, -w/2 * co + (pad - h/2) * sn, w * sn + pad * co,
            w/2 * co + (h/2 - rise) * sn, (h - rise) * co)
    row("across", -h/2, w - rise, h/2 - rise + palm, palm/4)
    # Use each shoulder's own side. Choose a diagonal between pointing out from the shoulder
    # and pointing into the side. Move closer to the arm line if the wrist would be out of reach.
    left_rises = (R.T @ drive)[1] < 0
    hands = ("left", "right") if left_rises else ("right", "left")
    times, goals = np.zeros(len(points)), [{} for _ in points]
    for i, hand in enumerate(hands):
        side = 1. if hand == "left" else -1.
        shoulder = np.array(SHOULDER) * [1, side, 1]
        wrist = np.array(WRIST) * [1, side, 1]
        path = [R.T @ (np.r_[centre, floor] + pair[i][0] * drive + pair[i][1] * up - origin) for _, pair in points]
        inward = (R.T @ drive)[:2] * (1 - 2*i)
        outward = (path[1] - shoulder)[:2]
        outward /= max(np.linalg.norm(outward), 1e-9)
        if any(not all(lo <= v <= hi for v, (lo, hi) in zip(g, HAND_BOX)) for g in path):
            return {"pair_skipped": f"{hand} path outside hand bounds. Change body pose and measure again."}
        for mix in np.linspace(.5, 1, 21):
            f = mix * outward + (1 - mix) * inward
            if np.linalg.norm(f) < 1e-6:
                continue
            f /= np.linalg.norm(f)
            # The wrist must remain behind the fingers on the outside of the side.
            if f @ inward * abs(WRIST[0]) < palm:
                continue
            yaw = round(math.degrees(math.atan2(f[1], f[0])), 1)
            pitches = [round(pitch / 2 if i == 0 and k >= 2 else pitch, 1) for k in range(len(path))]
            poses = [hand_matrix(p, 0., yaw) for p in pitches]
            if all(ARM_RANGE[0] <= np.linalg.norm(g + m @ wrist - shoulder) <= ARM_RANGE[1] for g, m in zip(path, poses)):
                break
        else:
            return {"pair_skipped": f"No inward {hand} approach in estimated reach. Turn or reposition for access and measure again."}
        prev = np.array([s[f"{hand}_{key}"] for key in "xyz"])
        rot = hand_matrix(*(s[f"{hand}_{key}_deg"] for key in ("pitch", "roll", "yaw")))
        for k, (g, pose) in enumerate(zip(path, poses)):
            turn = math.degrees(math.acos(float(np.clip((np.trace(rot.T @ pose) - 1) / 2, -1, 1))))
            times[k] = max(times[k], np.linalg.norm(g - prev)/STEP_M, turn/STEP_DEG)
            goals[k].update({f"{hand}_{key}": v for key, v in zip("xyz", _tip_vec(g))})
            if not k:
                goals[k].update({f"{hand}_pitch_deg": pitches[k], f"{hand}_roll_deg": 0, f"{hand}_yaw_deg": yaw})
            elif pitches[k] != pitches[k-1]:
                goals[k][f"{hand}_pitch_deg"] = pitches[k]
            prev, rot = g, pose
    return {"rising_hand": hands[0], "open_hands_fixed_body": [
                {"phase": p[0], "steps_needed": int(math.ceil(t - 1e-6)) + SETTLE, "goal": g} for p, t, g in zip(points, times, goals)],
            "if_nearly_upright_add_to_measured_xyz": {hands[0]: _tip_vec(R.T @ up * palm), hands[1]: _tip_vec(R.T @ drive * (h + palm/2))},
            "check": "No collision check. Clear the load before turning wrists. Later goals retain the outside angles unless changed. "
                     "Check achieved angles before pressing and restore them after a stop. Verify low and high side contacts before lifting. "
                     "If body or load shifts, remeasure. Check tilt after each stroke. "
                     "Only when nearly upright over support, unload above and slide the low hand flat out before lifting it. Recheck reach for exit."}


class Memory(EpisodeMemory):
    """RoboLab's episode archive plus the calculators, which see only the last observation's images, calibration and state."""
    cameras: dict = {}
    images: dict = {}
    state: dict = {}

    def call(self, tool, arguments):
        if tool not in EXTRA:
            return super().call(tool, arguments)
        a = self._require_arguments(arguments, set(EXTRA[tool][1]))
        try:
            return getattr(self, "_" + tool)(**a)
        except MemoryToolError:
            raise
        except (KeyError, TypeError, ValueError) as e:
            raise MemoryToolError(f"{tool}: {e!r}; cameras are {sorted(self.cameras)}") from None

    def _read_skill(self, name=None):
        try:
            text = SKILLS.read(name)
        except ValueError as exc:
            raise MemoryToolError(str(exc)) from None
        return [{"type": "input_text", "text": text}]

    def _crop(self, camera, u0, v0, u1, v1):
        im = self.images[camera]; w, h = im.size
        box = [int(max(0, min(1, u0)) * w), int(max(0, min(1, v0)) * h), int(max(0, min(1, u1)) * w), int(max(0, min(1, v1)) * h)]
        if box[2] - box[0] < 8 or box[3] - box[1] < 8:
            raise ValueError("box is empty or under 8 pixels")
        c = im.crop(box); k = min(8.0, 640 / max(c.size)); c = c.resize((round(c.width * k), round(c.height * k)), Image.LANCZOS)
        b = io.BytesIO(); c.save(b, format="JPEG", quality=90)
        mapping = f" | Full u = ({box[0]} + crop_u * {box[2] - box[0]}) / {w}, v = ({box[1]} + crop_v * {box[3] - box[1]}) / {h}. Crop u,v in 0..1."
        return [{"type": "input_text", "text": f"{camera} pixels {box} enlarged {k:.1f}x{mapping}"},
                {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode(), "detail": "original"}]

    def _project_point(self, x, y, z):
        out = {}
        for n, c in self.cameras.items():
            p = np.array(c["R"]).T @ (np.array([x, y, z], float) - np.array(c["t"]))
            u, v = (c["cx"] + c["fx"] * p[0] / p[2], c["cy"] + c["fy"] * p[1] / p[2]) if p[2] > 1e-3 else (None, None)
            out[n] = ({"u": round(u, 4), "v": round(v, 4), "depth_m": round(float(p[2]), 4), "in_image": bool(0 <= u <= 1 and 0 <= v <= 1)}
                      if u is not None else "behind the camera")
        return [{"type": "input_text", "text": json.dumps(out)}]

    def _triangulate(self, camera_a, u_a, v_a, camera_b, u_b, v_b):
        if camera_a == camera_b:
            raise ValueError("two different cameras are needed")
        o, d = [], []
        for n, u, v in ((camera_a, u_a, v_a), (camera_b, u_b, v_b)):
            c = self.cameras[n]; r = np.array(c["R"]) @ np.array([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], 1.0])
            o.append(np.array(c["t"], float)); d.append(r / np.linalg.norm(r))
        m = np.stack([d[0], -d[1]], 1); s, *_ = np.linalg.lstsq(m, o[1] - o[0], rcond=None)
        p, q = o[0] + s[0] * d[0], o[1] + s[1] * d[1]
        if min(s) <= 0:
            raise ValueError("the rays meet behind a camera: the pixels do not match")
        out = {"point": [round(float(x), 4) for x in (p + q) / 2], "ray_gap_m": round(float(np.linalg.norm(p - q)), 4)}
        a, b = self.cameras[camera_a], self.cameras[camera_b]
        out["pixel_sensitivity_m"] = pixel_sensitivity(a, b, [u_a, v_a, u_b, v_b], (*self.images[camera_a].size, *self.images[camera_b].size))
        frame = (self.state or {}).get("torso_frame_in_base")
        if frame:
            out["point_base_m"] = base_point(out["point"], frame)
        return [{"type": "input_text", "text": json.dumps(out)}]

    def _plan_tip(self, camera, top_uv, support_z, bottom_uv=None, height_m=None, support_xy=None, toward_xy=None):
        floor = _tip_numbers([support_z], 1, "support_z")[0]
        frame = self.state["torso_frame_in_base"]
        R = _rot(2, math.radians(frame["yaw_deg"])) @ _rot(1, math.radians(frame["pitch_deg"])) @ _rot(0, math.radians(frame["roll_deg"]))
        origin = np.array(frame["origin_m"])
        centre, h, axes, miss, sensitivity = _top_rectangle(self.cameras[camera], self.images[camera].size, R, origin, floor, top_uv, bottom_uv, height_m)
        bounds = None
        if support_xy is not None:
            bounds = _tip_numbers(support_xy, 4, "support_xy").reshape(2, 2)
            if np.any(bounds[:, 0] >= bounds[:, 1]):
                raise ValueError("support_xy is [x_min,x_max,y_min,y_max] in base m")
        options = [(u * sign, w, length) for u, w, length in axes for sign in (1, -1)]
        rooms = [_landing(centre, h, *option, bounds) for option in options]
        out = {"base_centre_xy": _tip_vec(centre), "height_m": round(float(h), 4),
               "corner_misfit_m": round(float(miss), 4), "pixel_sensitivity_m": round(float(sensitivity), 4),
               "assumes": "Level top. Margins in m, negative outside. Centred = no centre travel, edge = fixed pivot. Allow extra for slip, picking and height errors.",
               "options": [room for room, _ in rooms]}
        if bounds is not None:
            rad = sum(abs(u)*w/2 for u,w,_ in axes)
            out["starting_margin"] = round(float(min(np.minimum(centre - bounds[:,0], bounds[:,1] - centre) - rad)), 4)
        if toward_xy is not None:
            toward = _tip_numbers(toward_xy, 2, "toward_xy")
            if not toward.any():
                raise ValueError("need a nonzero direction toward the landing side")
            i = max(range(len(options)), key=lambda j: toward @ options[j][0])
            d, w, length = options[i]
            room, shift = rooms[i]
            out.update(selected_toward=_tip_vec(d), pivot_midpoint_base=_tip_vec([*(centre + d*w/2), floor]),
                       rising_side_top_midpoint_base=_tip_vec([*(centre - d*w/2), floor+h]),
                       uniform_fixed_edge_balance_deg=round(math.degrees(math.atan2(w, h)), 1))
            if bounds is None:
                out["clearance"] = "Unchecked. Compare footprints with clear support before proceeding."
            elif min(abs(out["starting_margin"]), abs(room["centred_margin"]), abs(room["edge_margin"])) <= miss + sensitivity:
                out["clearance"] = "A margin is within the corner error plus one pixel of zero. Recheck or make more room."
            if bounds is not None and (shift is None or np.any(shift)):
                out["pair_skipped"] = "Insufficient room. Check the selected direction, shift low with extra clearance or choose another edge, then remeasure."
            elif max(sensitivity, miss) * 2 >= min(w, length, h):
                out["pair_skipped"] = "Uncertain dimensions. Change the view or check height."
            elif np.linalg.norm(R[:2, 2]) * max(h, w) > HAND_SHAPES["open"][2][2]:
                out["pair_skipped"] = "Level the torso for opposed contact and measure again."
            else:
                out.update(_tip_strokes(self.state, R, origin, centre, floor, d, w, length, h))
        return [{"type": "input_text", "text": json.dumps(out, allow_nan=False)}]

    def _plan_hand(self, hand, x, y, z, frame, point=None, velocity=None, pitch_deg=None, roll_deg=None, yaw_deg=None, shape=None, bar_thickness=None, **torso):
        """The hand goal that puts one point at a place, with the body pose that gets it there soonest, at this robot's speed limits."""
        if hand not in ("left", "right") or frame not in ("torso", "base"):
            raise ValueError("hand is left or right, frame is torso or base")
        if shape is not None and shape not in HAND_SHAPES or bar_thickness is not None and not 0 < bar_thickness < 1:
            raise ValueError(f"shape is one of {list(HAND_SHAPES)}, bar_thickness is in metres")
        s, side = self.state, 1.0 if hand == "left" else -1.0
        q0 = [float(s[f"torso_{i}"]) for i in range(6)]
        rest = [float((s.get("torso_target") or {}).get(f"torso_{i}", q0[i])) for i in range(6)]  # a joint that the goal leaves out goes on to its last target
        r0, o0 = torso_pose(q0)
        grasp = np.array([float(s[f"{hand}_{c}"]) for c in "xyz"])
        asked = [float(s[f"{hand}_{k}_deg"] if v is None else v) for k, v in (("pitch", pitch_deg), ("roll", roll_deg), ("yaw", yaw_deg))]
        h0, h1 = hand_matrix(*(s[f"{hand}_{k}_deg"] for k in ("pitch", "roll", "yaw"))), hand_matrix(*asked)
        held = np.zeros(3) if point is None else h0.T @ (np.array(point, float) - grasp)  # the point in the hand's own axes: it stays there
        if point is None and bar_thickness is not None:
            held = np.array([BAR_SEAT[0] - bar_thickness / 2, -side * BAR_SEAT[1], BAR_SEAT[2] - bar_thickness / 2])
        target = np.array([x, y, z], float)
        target = target if frame == "base" else r0 @ target + o0
        drift = np.zeros(3) if velocity is None else np.array(velocity, float) / 30
        moving = bool(drift.any())
        if not (held.shape == drift.shape == (3,) and np.isfinite([*target, *drift, *held, *asked]).all()):
            raise ValueError("x, y, z, the angles, point and velocity must be finite numbers")
        wrist, shoulder = h1 @ (np.array(WRIST) * [1, side, 1]), np.array(SHOULDER) * [1, side, 1]
        pads, finger = {}, 0.0
        if shape is not None:
            pads = {p: np.array(o) * [1, -side, 1] for p, o in zip(PADS, HAND_SHAPES[shape])}
            gaps = [np.linalg.norm(h0.T @ (np.array(s[f"{hand}_{p}_tip"]) - grasp) - o) for p, o in pads.items() if s.get(f"{hand}_{p}_tip")]
            finger = float(max(gaps, default=0.0)) / STEP_PAD * (1.6 if shape == "grip" else 1.0)  # the pads travel on an arc
        twist = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(h0.T @ h1)) - 1) / 2)))) / STEP_DEG
        q1 = [rest[i] if torso.get(f"torso_{i}") is None else float(torso[f"torso_{i}"]) for i in range(6)]
        given = torso.get("torso_5") is not None
        wait = np.arange(601 if moving else 1)  # for a moving target: the steps from now at which it is met

        def search(poses, spare):
            best = None
            for q in sorted(poses, key=lambda q: max(abs(a - b) for a, b in zip(q, q0))):  # smallest body motion first
                r1, o1 = torso_pose(q)
                goal = (target + drift * wait[:, None] - o1) @ r1 - h1 @ held  # the grasp point in the torso frame after the body motion
                dist = np.linalg.norm(goal + wrist - shoulder, axis=1)
                miss = np.maximum(np.maximum(dist - ARM_RANGE[1] + spare, ARM_RANGE[0] + spare - dist), 0)
                body = max(abs(a - b) for a, b in zip(q, q0)) / STEP_BODY
                parts = np.stack([np.linalg.norm(goal - grasp, axis=1) / STEP_M, *(np.full(len(goal), v) for v in (twist, body, finger))], 1)
                need = np.ceil(parts.max(1) - 1e-6) + SETTLE
                late = np.maximum(need - wait, 0) if moving else np.zeros(1)
                fits = np.flatnonzero((miss == 0) & (late == 0))
                i = int(fits[0]) if len(fits) else int(np.argmin(miss + late * 1e-3))
                move, steps = int(need[i]), int(max(need[i], wait[i]))
                rank = (not len(fits), round(float(miss[i]), 3))
                if best is None or rank < best[0] or (rank == best[0] and steps <= best[1] - 4):  # a larger motion must save 4 steps
                    best = (rank, steps, q, goal[i], float(dist[i]), parts[i], target + drift * wait[i], r1, float(late[i] if moving else 0), move)
            return best

        def free_search(legs, shift):
            turns = {rest[5], *(k / 20 for k in range(-47, 48))}
            best = search([[*legs, t] for t in turns], 0.02)  # 2 cm spare keeps the elbow a little bent
            if not moving:  # a turn also swings the view, the other arm and the hand's angles: for a still target it must save half a second
                stay = search([[*legs, rest[5]]], 0.01)
                if not stay[0][0] and stay[1] <= best[1] + 15:
                    return stay
            if shift and (moving or best[0][0]):
                ahead = [p for p in (carry_chest([*legs, 0.0], f) for f in CHEST_FORWARD) if p]
                more = search([[*legs, best[2][5]], *([*p[:5], t] for p in ahead for t in turns)], 0.02)
                best = more if more[0] < best[0] or (more[0] == best[0] and more[1] <= best[1] - 4) else best
            return best

        legs_given = any(torso.get(f"torso_{i}") is not None for i in (1, 2, 3))
        best = search([q1], 0.0) if given else free_search(q1[:5], not legs_given)
        free = free_search([q1[0], *rest[1:4], q1[4]], True) if given or legs_given else best
        _, steps, q, goal, dist, parts, place, r1, need_late, move = best
        short = round(max(dist - ARM_RANGE[1], ARM_RANGE[0] - dist, 0.0), 3)
        out = {f"{hand}_{c}": round(float(v), 4) for c, v in zip("xyz", goal)}
        out.update({f"{hand}_{k}_deg": round(v, 1) for k, v in zip(("pitch", "roll", "yaw"), asked)})
        out.update({f"{hand}_{p}_{c}": round(float(v), 4) for p, o in pads.items() for c, v in zip("xyz", goal + h1 @ o)})
        out.update({f"torso_{i}": round(q[i], 4) for i in range(6) if abs(q[i] - rest[i]) > 1e-9})
        ans = {"goal": out, "steps_needed": move, "slowest": ("hand travel", "hand turn", "body", "fingers")[int(np.argmax(parts))],
               **({"meet_in_steps": steps} if moving else {}),
               "reach": {"ok": short == 0, "wrist_to_shoulder_m": round(dist, 3), "allowed_m": list(ARM_RANGE)},
               "point_at_end_base_m": [round(float(v), 4) for v in place], "hand_forward_base": [round(float(v), 2) for v in r1 @ h1[:, 0]]}
        if (given or legs_given) and not free[0][0] and (best[0][0] or steps >= free[1] + 8):
            ans["better_body"] = {**{f"torso_{i}": round(free[2][i], 2) for i in (1, 2, 3, 5) if abs(free[2][i] - rest[i]) > 0.01}, "steps_needed": free[9],
                                  **({"meet_in_steps": free[1]} if moving else {}), "point_at_end_base_m": [round(float(v), 2) for v in free[6]]}
        if short > 0:
            ans["hint"] = f"Out of reach by {short} m. Try another torso turn, the chest further forward or lower, other hand angles or the other hand."
        elif moving and need_late > 0:
            ans["hint"] = "The target leaves reach before the hand can get there."
        elif not all(lo <= v <= hi for v, (lo, hi) in zip(goal, HAND_BOX)):
            ans["hint"] = "Outside the allowed goal bounds."
        force = s.get("pad_force_N")  # a feature keeps its place in the hand only while the grip holds: show what presses now
        force = force.get(hand) if point is not None and isinstance(force, dict) else None
        if isinstance(force, dict):
            ans["loaded_pads"] = {p: round(float(force[p]), 1) for p in PADS if float(force.get(p) or 0) > 0.1}
            if len(set(ans["loaded_pads"]) - {"thumb"}) < 2:
                ans["grip_hint"] = ("Fewer than two fingers press on it besides the thumb, so it can turn or slip in the hand and the feature may not follow. "
                                    "Close deeper or grasp again while the object still has support.")
        return [{"type": "input_text", "text": json.dumps(ans)}]


def episode_link(run, episode):
    """Resolve only a relative run name under this server's private episode root."""
    if (not isinstance(run, str) or not run or Path(run).is_absolute()
            or any(part in ("", ".", "..") for part in run.split("/"))):
        raise ValueError("Invalid run name")
    link = ROOT / run / "astra" / f"episode_{int(episode):06d}" / "env_000"
    if link.resolve() != link:
        raise ValueError("Unexpected link in run directory")
    return link


class Episode:
    def __init__(self, b):
        signin = SignIn()
        if b.get("skills_sha256") != SKILLS.manifest_sha256 or not b["instructions"].endswith(SKILLS.instructions("")):
            raise ValueError("Client and server must use the same skill release and index")
        self.meta = b
        link = episode_link(b["run"], b["episode"])
        # Keep the random archive and the run link local. Model image references are relative.
        self.memory = Memory(ROOT.parent / "ep" / secrets.token_hex(6), policy="agent", episode_idx=0, env_id=0)
        link.mkdir(parents=True, exist_ok=True)
        n = len(list(link.glob("attempt_*"))); (link / f"attempt_{n:03d}").symlink_to(self.memory.path)
        model = Model(signin, MODEL, EFFORT, str(uuid.uuid4()), SUMMARY)
        self.session = Session(memory=self.memory, instructions=b["instructions"], tools=[*MEMORY_SPECS, *EXTRA_SPECS, *b["tools"]],
                               output_names={t["name"] for t in b["tools"]}, model=model, record=Record(self.memory.path))
        (self.memory.path / "instructions.txt").write_text(b["instructions"]); self.calls = 0; self.t = time.time(); self.failed = False
        (self.memory.path / "thread.json").write_text(json.dumps({"transport": "dex-harness (OpenAI Responses API, Sign in with ChatGPT)",
                                                                  "thread_id": model.session_id, "model": MODEL, "effort": EFFORT, "summary": SUMMARY,
                                                                  "workspace": str(self.memory.path), "harness": HARNESS}, indent=1))

    def act(self, b):
        if self.failed: raise RuntimeError("Session is closed or failed; create a fresh episode session")
        blocks = []
        if b.get("images"):
            self.memory.cameras = b["cameras"]; self.memory.images = {}; self.memory.state = b.get("state") or {}  # for point_base_m
        blocks.append({"type": "text", "text": b["text"]})
        for n, data in b.get("images", []):
            if not isinstance(data, str) or len(data) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
                raise ValueError("Invalid camera image size")
            with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as image:
                if image.width * image.height > 32_000_000:
                    raise ValueError("Camera image exceeds pixel limit")
                self.memory.images[n] = image.convert("RGB")
            blocks += [{"type": "text", "text": f"Camera: {n}"}, {"type": "image", "mimeType": "image/jpeg", "data": data}]
        s = time.time()
        try:
            r = self.session.query(blocks)
        except BaseException:
            self.failed = True; raise
        self.calls += 1
        u = self.session.usage(); (self.memory.path / "token_usage.json").write_text(json.dumps(u, indent=2, sort_keys=True))
        self.record(b, blocks, r, s)
        print(f"[{time.strftime('%H:%M:%S')}] call {self.calls} {time.time() - s:.1f}s requests {r.requests} "
              f"tokens {u['total']['totalTokens']} cached {u['total']['cachedInputTokens']} {json.dumps(r.tool_call['arguments'])[:260]}", flush=True)
        return {"turn": self.calls - 1, "arguments": r.tool_call["arguments"], "seconds": round(time.time() - s, 2), "usage": u["total"],
                "analysis_calls": r.memory_calls}

    def record(self, b, blocks, r, began):
        """One line per model turn: exact input, reasoning summary, every tool call with its result, the final action,
        and the requests and compactions of the turn."""
        d = self.memory.path; n = self.calls - 1
        imgs = json.loads((d / "observations" / f"{r.observation_id:06d}" / "prompt.json").read_text())["images"]
        calls = []
        for i, c in enumerate(r.calls):
            out = []
            for x in c["content"]:
                if x.get("type") == "input_image":
                    f = d / "tool_images" / f"{n:04d}_{i:02d}_{len(out)}.jpg"; f.parent.mkdir(exist_ok=True)
                    f.write_bytes(base64.b64decode(x["image_url"].split(",", 1)[1])); out.append({"type": "image", "path": str(f.relative_to(d))})
                else:
                    out.append({"type": "text", "text": x.get("text", "")})
            calls.append({"tool": c["tool"], "arguments": c["arguments"], "success": c["success"], "result": out})
        rec = {"turn": n, "observation_id": r.observation_id, "turn_id": r.turn_id, "input_text": [x["text"] for x in blocks if x["type"] == "text"],
               "images": [{"path": i["path"], "label": i["label"]} for i in imgs], "reasoning_summary": r.reasoning_summary,
               "assistant_text": r.assistant_text, "tool_calls": calls, "action": r.tool_call, "item_types": r.item_types,
               "usage": self.session.usage(), "timing": r.timing, "requests": r.requests, "compacted": r.compacted,
               "began_unix": began, "ended_unix": time.time()}
        with open(d / "turns.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())

    def result(self, b):
        with open(self.memory.path / "executed.jsonl", "a") as f:
            f.write(json.dumps(b) + "\n"); f.flush(); os.fsync(f.fileno())
        self.memory.record_event("host_result", dict(b))

    def close(self):
        s = self.session
        (self.memory.path / "closed.json").write_text(json.dumps({
            "turns": self.calls, "model": f"{MODEL}-{EFFORT}", "closed_unix": time.time(), "run": self.meta["run"], "episode": self.meta["episode"], "tools": self.meta["tools"],
            "thread_id": s.thread, "harness": HARNESS, "transport": "dex-harness (OpenAI Responses API, Sign in with ChatGPT)",
            "requests": s.requests, "compactions": s.compactions, "reasoning_summary": SUMMARY}, indent=1))


from settings import commit  # noqa: E402
HARNESS = {**commit(), "skills_sha256": SKILLS.manifest_sha256, "version": json.loads((HERE / "card.json").read_text())["name"]}  # as of the start of this server
ep, lock = None, threading.Lock()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        global ep
        auth = self.headers.get_all("authorization", [])
        if len(auth) != 1 or not auth[0].isascii() or not hmac.compare_digest(auth[0], f"Bearer {TOKEN}"):
            return self.out(401, {"error": "token"})
        sizes = self.headers.get_all("content-length", [])
        if len(sizes) != 1 or "transfer-encoding" in self.headers:
            return self.out(400, {"error": "expected a single content length"})
        try:
            size = int(sizes[0])
            if not 0 < size <= MAX_BODY:
                return self.out(413, {"error": "invalid body size"})
            b = json.loads(self.rfile.read(size))
            if not isinstance(b, dict):
                raise ValueError
        except (ValueError, RecursionError):
            return self.out(400, {"error": "expected a JSON object"})
        with lock:
            try:
                if self.path in ("/start", "/close") and ep is not None:
                    ep.close(); ep = None
                if self.path == "/start":
                    ep = Episode(b); print("== episode", b["run"], b["episode"], flush=True); return self.out(200, {"started": True})
                if self.path == "/act": return self.out(200, ep.act(b))
                if self.path == "/result":
                    ep and ep.result(b); return self.out(200, {})
                if self.path == "/close": return self.out(200, {})
                self.out(404, {"error": "unknown command"})
            except Exception:
                traceback.print_exc()
                self.out(500, {"error": "See the private model host log"})

    def out(self, code, obj):
        d = json.dumps(obj).encode(); self.send_response(code); self.send_header("content-length", str(len(d))); self.end_headers(); self.wfile.write(d)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
