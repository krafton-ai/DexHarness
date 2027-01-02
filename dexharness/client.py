"""The part of the harness that runs beside the simulator: what the model is told, when it is asked, what happens to a bad answer.
Everything about the robot and the task comes from the adapter (`b`), see docs/transfer.md."""
import http.client, json, math, urllib.parse
from pathlib import Path
from skill_library import SkillLibrary

SKILLS = SkillLibrary(Path(__file__).resolve().parent / "skills")

NAME = json.loads((Path(__file__).resolve().parent / "card.json").read_text())["name"]
MAX_STEPS = 30          # longest time one target is held, in control steps
MAX_DECISIONS = 150     # per episode; after that the robot holds
STOP_PAD_N = 0.1        # a goal stops for a "no" hand when a pad that read 0 at its start reads more
STOP_ARM_RAD = 0.09      # ... or when an arm joint lags its command by this much
STOP_HOLD = 3            # control steps the hands then stay where they are before the next turn
HELD_STEPS = 5          # held when every attempt of a turn was rejected
PAD_FORCES = True       # DexBench's official fingertip contact forces (fingertip_contact_force) in the measured state as pad_force_N

#: The common instructions and rules precede the task instruction.
PROMPT_COMMON = (Path(__file__).resolve().parent / "prompt_common.md").read_text(encoding="utf-8").strip()
PROMPT_RULES = (Path(__file__).resolve().parent / "prompt_rules.md").read_text(encoding="utf-8").strip()
PROMPT = f"{PROMPT_COMMON}\n\n{PROMPT_RULES}"
#: Description of execute_goal and its fields.
GOAL_TEXT = ("Propose one goal for host validation. Supply steps, both expect_touch values and note. Omitted targets persist. Specify all "
             "xyz for a named pad. After capture end the turn without further calls.")
EXPECT_TOUCH_TEXT = ("For each whole arm and hand, yes from intended contact until release, including while it carries, turns or tilts a held object "
                     "through free space. no only for an empty hand that should touch nothing. A sensed new contact on a no hand stops that side "
                     "abruptly. The other may continue.")
NOTE_TEXT = "One short observation and the intended effect of this motion."


def _turn(vector, axis, degrees):
    """The vector turned about one fixed axis (0 x, 1 y, 2 z) by `degrees`."""
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    result = list(vector)
    result[i] = c * vector[i] - s * vector[j]
    result[j] = s * vector[i] + c * vector[j]
    return result


def hand_axes(state, hand):
    """The measured hand's zero-curl finger direction and palm normal in the torso frame: the hand's angles applied in the goal's
    order, pitch about y, then roll about x, then yaw about z, fixed axes, 4 places."""
    def rotate(axis):
        v = _turn(axis, 1, state[hand + "_pitch_deg"])
        v = _turn(v, 0, state[hand + "_roll_deg"])
        v = _turn(v, 2, state[hand + "_yaw_deg"])
        return [round(n, 4) for n in v]
    return {"forward": rotate([1, 0, 0]), "palm_normal": rotate([0, 0, -1])}


def hand_frame(state, hand, angles, vector):
    """A torso-frame vector along the hand's own axes at the given angles: the goal's order undone (yaw, roll, pitch)."""
    v = _turn(vector, 2, -angles[2])
    v = _turn(v, 0, -angles[1])
    return _turn(v, 1, -angles[0])


ANGLES, PADS = ("pitch_deg", "roll_deg", "yaw_deg"), ("thumb", "index", "middle", "ring", "pinky")
BENT_M = 0.01           # about the width of a finger pad


def named_shape(state, hand, args, pose):
    """The pads that a goal names, along the hand's own axes from the grasp point of that goal. `pose` is the hand pose the goal stands for."""
    angles = [pose[a] for a in ANGLES]
    return {p: hand_frame(state, hand, angles, [float(args[f"{hand}_{p}_{c}"]) - pose[c] for c in "xyz"])
            for p in PADS if all(args.get(f"{hand}_{p}_{c}") is not None for c in "xyz")}


def shape_bent(state, hand, shape, feedback):
    """Pads whose finger targets stand at least BENT_M from the shape that was named: the pad's distance from its named place in the measured hand, less what the
    finger still has to go to its own target (both are measured, so the rest is how far the host has moved that target)."""
    tips = ((feedback or {}).get(hand) or {}).get("fingertips") or {}
    angles, out = [state.get(f"{hand}_{a}") for a in ANGLES], {}
    if None in angles:
        return out
    for pad, want in shape.items():
        tip, f = state.get(f"{hand}_{pad}_tip"), tips.get(pad) or {}
        if not tip or f.get("finger_to_go_m") is None or (f.get("out_of_reach_m") or 0) > BENT_M / 2:  # a place the finger cannot reach: the host says so itself
            continue
        now = hand_frame(state, hand, angles, [tip[i] - state[f"{hand}_{c}"] for i, c in enumerate("xyz")])
        moved = math.dist(now, want) - f["finger_to_go_m"]
        if moved >= BENT_M:
            out[pad] = round(moved, 3)
    return out


def decision_support(decision, state, feedback, shapes=None):
    """The decisions left including this one,
    each hand's axes when the state has its three angles, and for each early stop of the last goal its event beside that hand's pad
    loads now."""
    out = {"decisions_left_including_current": max(0, MAX_DECISIONS - decision)}
    axes = {hand: hand_axes(state, hand) for hand in ("left", "right") if all(f"{hand}_{a}_deg" in state for a in ("pitch", "roll", "yaw"))}
    if axes:
        out["hand_axes_torso"] = axes
    bent = {hand: b for hand, (shape, _) in (shapes or {}).items() if (b := shape_bent(state, hand, shape, feedback))}
    if bent:
        out["shape_bent_m"] = bent
    stops = (feedback or {}).get("stopped_early") or []
    if stops:
        loads = state.get("pad_force_N") or {}
        out["stop_check"] = [{"hand": stop["hand"], "event": stop["why"], "pad_force_N_now": loads.get(stop["hand"])} for stop in stops]
    return out


class Rejected(Exception):
    """The adapter's word for an answer that cannot be executed; its text goes back to the model."""


class Client:
    def __init__(self, url, token, max_attempts):
        endpoint = urllib.parse.urlsplit(url)
        if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or not endpoint.port
                or endpoint.netloc != f"127.0.0.1:{endpoint.port}" or not token):
            raise ValueError("Expected a loopback DexHarness host and a session token")
        self.port = endpoint.port
        self.token, self.max_attempts = token, max_attempts
        self.new_episode()

    def new_episode(self):
        self.started, self.decisions, self.turn, self.torso_target = False, 0, None, {}
        self.hand_target, self.shapes = {}, {}  # the hand pose that the model named last; per hand the pads it named and the goals since then

    def post(self, path, body):
        # The session token stays on loopback, with no proxy or HTTP redirects.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1500)
        try:
            conn.request("POST", path, json.dumps(body).encode(), {"Authorization": f"Bearer {self.token}"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"DexHarness host returned HTTP {response.status}")
                return json.loads(response.read())
        finally:
            conn.close()

    def describe(self, b):
        """The instructions and the one action tool, from what the adapter says about the robot and the task."""
        self.hz = b.hz
        self.instructions = SKILLS.instructions(f"{PROMPT}\n\n{b.texts()['recipe']}")
        props = {**b.action_properties(), "steps": {"type": "integer", "minimum": 1, "maximum": MAX_STEPS,
                 "description": f"How long to pursue this goal, in control steps at {b.hz} Hz: an integer from 1 to {MAX_STEPS} ({MAX_STEPS} = {MAX_STEPS / b.hz:g} s). Never more."},
                 "expect_touch": {"type": "object", "properties": {h: {"type": "string", "enum": ["yes", "no"]} for h in ("left", "right")}, "required": ["left", "right"], "additionalProperties": False,
                                  "description": EXPECT_TOUCH_TEXT}}
        props["note"] = {**props["note"], "description": NOTE_TEXT}
        self.tool = {"type": "function", "name": "execute_goal", "description": GOAL_TEXT,
                     "inputSchema": {"type": "object", "properties": props, "required": ["note", "steps", "expect_touch"], "additionalProperties": False}}

    def remember(self, args, state):
        """Keep, for each hand, the pose this goal stands for (omitted fields keep their targets) and the shape of the pads it names."""
        for hand in ("left", "right"):
            given = {k: float(args[f"{hand}_{k}"]) for k in ("x", "y", "z", *ANGLES) if args.get(f"{hand}_{k}") is not None}
            pose = {k: given.get(k, self.hand_target.get(f"{hand}_{k}", state.get(f"{hand}_{k}"))) for k in ("x", "y", "z", *ANGLES)}
            if None in pose.values():
                continue
            if all(args.get(f"{hand}_palm_{c}") is not None for c in "xyz") and state.get(f"{hand}_palm"):  # a goal for the palm: the same rigid pose
                angles = [state[f"{hand}_{a}"] for a in ANGLES]
                offset = hand_frame(state, hand, angles, [state[f"{hand}_palm"][i] - state[f"{hand}_{c}"] for i, c in enumerate("xyz")])
                v = _turn(offset, 1, pose["pitch_deg"])
                v = _turn(v, 0, pose["roll_deg"])
                v = _turn(v, 2, pose["yaw_deg"])
                given.update({c: float(args[f"{hand}_palm_{c}"]) - v[i] for i, c in enumerate("xyz")})
                pose.update({c: given[c] for c in "xyz"})
            if given:
                self.hand_target.update({f"{hand}_{k}": v for k, v in pose.items()})
            shape, (old, age) = named_shape(state, hand, args, pose), self.shapes.pop(hand, ({}, 0))
            if shape:
                self.shapes[hand] = ({**old, **shape}, 0)
            elif old and age < 1:  # checked in the two observations after the goal that named it: the time to lift with the shape named again
                self.shapes[hand] = (old, age + 1)

    def decide(self, b, state):
        """One turn: (goal, steps to hold it, the model's arguments)."""
        if not self.started:
            self.post("/start", {"run": b.run_name, "episode": b.episode, "instructions": self.instructions,
                                 "skills_sha256": SKILLS.manifest_sha256, "tools": [self.tool]}); self.started = True
        if self.decisions >= MAX_DECISIONS:
            return b.hold(state), 10 ** 9, {"note": "decision budget spent"}
        cams, imgs = b.cameras()
        msg = {"decision": self.decisions, **({"task": b.task} if self.decisions == 0 else {}),
               "measured_state": state, "motion_feedback": b.feedback(state), "cameras": cams}
        if (msg["motion_feedback"] or {}).get("stopped_early"):
            self.torso_target = {}  # a stop halts the torso where it is
            for stop in msg["motion_feedback"]["stopped_early"]:
                self.hand_target = {k: v for k, v in self.hand_target.items() if not k.startswith(str(stop.get("hand")))}  # and that arm
        msg["decision_support"] = decision_support(self.decisions, state, msg["motion_feedback"], self.shapes)  # last, in the archive too
        text, why = json.dumps(msg), None
        # A rejected proposal still spends a decision, even on the same observation.
        attempts = min(self.max_attempts, MAX_DECISIONS - self.decisions)
        for attempt in range(attempts):
            ans = self.post("/act", {"text": text, "images": imgs, "cameras": cams, "state": {**state, "torso_target": self.torso_target}} if attempt == 0 else {"text": text})
            args = dict(ans["arguments"]); self.decisions += 1
            try:
                steps = args.pop("steps", None); touch = args.pop("expect_touch", None)
                if not (isinstance(touch, dict) and set(touch) == {"left", "right"} and all(v in ("yes", "no") for v in touch.values())):
                    raise Rejected('expect_touch must be {"left": "yes" or "no", "right": "yes" or "no"}')
                if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
                    raise Rejected(f"steps must be an integer in [1, {MAX_STEPS}]")
                unknown = set(args) - b.fields()
                if unknown:
                    raise Rejected(f"unknown field(s) {sorted(unknown)}")
                self.turn = ans["turn"]
                goal = b.decode(args, state); args["expect_touch"] = touch
                if not all(math.isfinite(v) for v in goal):
                    raise Rejected("non-finite goal")
                self.torso_target = {**self.torso_target, **{k: float(v) for k, v in args.items() if k.startswith("torso_") and v is not None}}  # for plan_hand: omitted joints go on to these
                self.remember(args, state)
                b.log({"episode": b.episode, "decision": self.decisions, "time_left_s": state["time_left_s"], "steps": steps,
                       "arguments": args, "seconds": ans["seconds"], "usage": ans["usage"], "analysis_calls": ans["analysis_calls"], "attempt": attempt})
                print(f"[harness] ep {b.episode} d {self.decisions} left {state['time_left_s']}s steps {steps} ({ans['seconds']}s): {args.get('note', '')[:200]}", flush=True)
                return goal, steps, args
            except Rejected as e:
                why = str(e)[:600]; text = json.dumps({"rejected": why, "note": "Nothing was executed. Call execute_goal again with a valid goal."})
                b.log({"episode": b.episode, "decision": self.decisions, "rejected": why, "arguments": args})
                self.post("/result", {"turn": ans["turn"], "accepted": False, "reason": why})
        print(f"[harness] {attempts} rejected answers: hold ({why})", flush=True)
        return b.hold(state), HELD_STEPS, {"note": "held"}
