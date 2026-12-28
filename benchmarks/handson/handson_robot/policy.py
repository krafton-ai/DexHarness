"""Adapt HandsOn observations to the shared DexHarness client.
Each websocket request yields one EEF52 command. Only decisions need fresh images.
At 30 Hz, a goal can span up to 30 control steps.
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from . import wuji1 as W
from .adapter import EEF_AXES, N, PC, GoalAdapter, InvalidAgentResponse, angle_deg, matrix
from .kin import HANDSON
from .stops import arm_lag_enabled
from .wuji1 import FINGERS, HANDS

HZ = 30
CONTRACT = HANDSON / "evaluation/camera_contract.json"
VIEWS = (("main", "base"), ("wrist_left", "wrist_left"), ("wrist_right", "wrist_right"))  # (camera name, OpenPI key), DexBench's order
IMAGE_LONG_SIDE = 640  # as DexBench's 640x360 cameras


def load_client(folder):
    spec = importlib.util.spec_from_file_location("client", Path(folder) / "client.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["client"] = mod; spec.loader.exec_module(mod)
    return mod


def cv_from_gl(T):
    """A camera pose with OpenGL axes (x right, y up, looking along -z) -> OpenCV axes (x right, y down, looking along +z)."""
    T = np.array(T, float); T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0]); return T


def palm_T(p, rotvec):
    T = np.eye(4); T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix(); T[:3, 3] = p; return T


class Calibration:
    """Per camera: pose in the world (OpenCV axes) and normalized intrinsics, from HandsOn's published camera_contract.json: the main
    camera's nominal world pose with its lens distortion, the wrist cameras' nominal mount on the measured palm (the evaluator's own
    rule, cameras.py: measured palm pose @ nominal_camera_to_palm_opengl). The per-episode mount jitter (about 2 mm, 0.3 deg) is not known."""

    def __init__(self, path=CONTRACT):
        c = json.loads(Path(path).read_text())["cameras"]; self.spec = c
        for n in ("wrist_left", "wrist_right"):
            assert not any(c[n]["D_effective"]), f"{n}: undistorted expected"

    def intrinsics(self, name):
        s = self.spec[name]; K = np.array(s["K_effective"]); w, h = s["native_width_height"]
        out = {"fx": round(K[0, 0] / w, 5), "fy": round(K[1, 1] / h, 5), "cx": round(K[0, 2] / w, 5), "cy": round(K[1, 2] / h, 5)}
        if any(s["D_effective"]):
            out["dist"] = [round(float(v), 6) for v in s["D_effective"][:5]]
        return out

    def pose(self, name, state52):
        s = self.spec[name]
        if name == "main":
            return cv_from_gl(s["nominal_world_pose_opengl"])
        side = name.removeprefix("wrist_"); st = np.asarray(state52, float).reshape(2, 26)[0 if side == "right" else 1]
        return cv_from_gl(palm_T(st[:3], st[3:6]) @ np.array(s["nominal_camera_to_palm_opengl"]))

    def cameras(self, state52):
        out = {}
        for name, _ in VIEWS:
            T = self.pose(name, state52)
            out[name] = {"t": T[:3, 3].round(4).tolist(), "R": T[:3, :3].round(5).tolist(), **self.intrinsics(name)}
        return out


def project(cam, p):
    """A world point -> normalized (u, v) through a camera dict (with OpenCV distortion when it has `dist`)."""
    q = np.array(cam["R"]).T @ (np.asarray(p, float) - np.array(cam["t"])); x, y = q[0] / q[2], q[1] / q[2]
    if "dist" in cam:
        k1, k2, p1, p2, k3 = cam["dist"]; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        x, y = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return cam["cx"] + cam["fx"] * x, cam["cy"] + cam["fy"] * y, float(q[2])


class HarnessPolicy:
    hz = HZ

    def __init__(self, harness_dir, *, server_url, token_file, run_name, log_dir, max_attempts=3, profile=None, disable_arm_lag_stop=None):
        self.dir = Path(harness_dir); self.harness = load_client(self.dir)
        cfg = json.loads((self.dir / "handson.json").read_text()); self.cfg = cfg
        assert cfg["eef"] and cfg["no_grasp"] and cfg["hand"] == "generic", "only the eef + no_grasp setting is ported"
        assert cfg["eef_reference_frame"] == "world", "HandsOn has no torso: the hands' frame is the world"
        self.robot_side = cfg["robot_side"]
        self.profile = profile or "extended"
        if self.profile != "extended":
            raise ValueError("This adapter requires the extended observations")
        self.unexpected_contact_stop = True
        self.arm_lag_stop = arm_lag_enabled(cfg, disable_arm_lag_stop)
        self.harness.STOP_ARM_RAD = float(cfg["stop_arm_rad"])
        self.linear_speed = float(cfg["max_linear_speed"]); self.angular_speed_deg = float(cfg.get("max_angular_speed_deg", 90.0))
        self.grasp_s = float(cfg.get("grasp_s", 1.5))
        self.adapter = GoalAdapter(linear_speed=self.linear_speed, angular_speed_deg=self.angular_speed_deg, grasp_s=self.grasp_s, hz=HZ)
        self.calib = Calibration(); self.run_name = run_name
        self.log_dir = Path(log_dir); self.log_dir.mkdir(parents=True, exist_ok=True)
        self._pad_forces = bool(getattr(self.harness, "PAD_FORCES", False))
        self.client = self.harness.Client(server_url, Path(token_file).read_text().strip(), max_attempts)
        self.client.describe(self)
        (self.log_dir / "system_prompt.txt").write_text(self.client.instructions + "\n")
        (self.log_dir / "tool.json").write_text(json.dumps(self.client.tool, indent=1))
        self.episode = -1; self.task = None
        self._reset_episode()

    # ---- what client.py asks of a benchmark
    def texts(self): return {"recipe": ""}  # HandsOn gives the task text in the first observation

    def action_properties(self):
        return {k: {"type": "string"} if k == "note" else {"type": "number"} for k in self.adapter.fields}

    def fields(self): return set(self.adapter.fields)

    def decode(self, args, state):
        try:
            if not isinstance(args.get("note"), str):
                raise InvalidAgentResponse("note: a string is required")
            bad = [k for k, v in args.items() if k != "note" and v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)))]
            if bad:
                raise InvalidAgentResponse(f"{bad[0]}: a number is required")
            return np.asarray(self.adapter.decode_command({k: (float(v) if k != "note" and v is not None else v) for k, v in args.items()}, state), dtype=np.float64)
        except InvalidAgentResponse as e:
            raise self.harness.Rejected(str(e)) from None

    def hold(self, state): return self.adapter.hold_goal(state)

    def cameras(self):
        state52, images = self._now; cams = self.calib.cameras(state52); imgs, brightest = [], 0
        for name, _ in VIEWS:
            px = np.asarray(images[name])[..., :3].astype(np.uint8); brightest = max(brightest, int(px.max()))
            im = Image.fromarray(px); k = IMAGE_LONG_SIDE / max(im.size)
            if k < 1:
                im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
            b = io.BytesIO(); im.save(b, format="JPEG", quality=85); imgs.append([name, base64.b64encode(b.getvalue()).decode()])
        if brightest <= 2:
            print("[harness] NO PICTURES: all cameras are black", flush=True); raise RuntimeError("no pictures: all cameras are black")
        return cams, imgs

    def feedback(self, state): return self._feedback(state)

    def log(self, rec):
        with open(self.log_dir / "decisions.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ---- episodes
    def _reset_episode(self):
        self.adapter.reset(); self._plan, self._last, self._step, self._seg = None, None, 0, None
        self._watch, self._stops = None, []

    def start_episode(self, task):
        self.episode += 1; self.task = task; self._reset_episode(); self.client.new_episode()

    def end_episode(self, state=None):
        if self.client.started:
            try:
                self._flush(state); self.client.post("/close", {})
            except Exception as e:
                print("[harness] close:", e, flush=True)
        self.client.new_episode()

    # ---- every control step
    def _pads(self, obs):
        if "pad_force_N" not in obs:
            return None
        v = np.asarray(obs["pad_force_N"], float).reshape(-1); assert v.shape == (10,), v.shape
        right, left = v[:5], v[5:]  # HandsOn's order: right thumb..pinky, then left
        return {s: {f: round(float(x), 4) for f, x in zip(FINGERS, vals)} for s, vals in (("left", left), ("right", right))}

    def _arm(self, obs, key):
        if key not in obs:
            return None
        v = np.asarray(obs[key], float).reshape(-1); assert v.shape == (14,)
        return {"right": v[:7], "left": v[7:]}

    def step(self, obs):
        """One OpenPI request -> (EEF52 command (52,), render_next)."""
        t0 = time.time(); state52 = np.asarray(obs["state"], float).reshape(-1); assert state52.shape == (52,)
        images = {name: obs[key] for name, key in VIEWS}
        fresh = bool(np.asarray(obs.get("images_fresh", True)))
        image_step = int(np.asarray(obs.get("image_step", -1)))
        required = {"arm_joint_pos": 14, "arm_joint_target": 14, "pad_force_N": 10, "time_left_s": 1}
        if any(k not in obs for k in required):
            raise ValueError("Extended profile requires all four extra observations")
        for key, size in required.items():
            values = np.asarray(obs[key], dtype=float)
            if values.size != size or not np.isfinite(values).all():
                raise ValueError(f"Invalid {key}, expected {size} finite values")
            if key in ("time_left_s", "pad_force_N") and (values < 0).any():
                raise ValueError(f"Invalid negative {key}")
        arm_q = self._arm(obs, "arm_joint_pos")
        self.arm_assigned = None
        # From the live controller receipt. Without it the assignment stays unknown.
        if "arm_control_enabled" in obs:
            flags = np.asarray(obs["arm_control_enabled"])
            if flags.shape != (2,) or not np.isin(flags, [0, 1]).all():
                raise ValueError("Invalid arm assignment, expected right and left flags")
            self.arm_assigned = dict(right=bool(flags[0]), left=bool(flags[1]))
        self.adapter.observe(state52, arm_q)
        tl = obs.get("time_left_s"); state = self.adapter.state(None if tl is None else round(float(np.asarray(tl).item()), 1))
        if self._pad_forces:
            state["pad_force_N"] = self._pads(obs)
        if self._watch is not None and self._plan is not None and self._plan["done"] < self._plan["steps"]:
            self._check_touch(obs, state)
        decided = False
        if self._plan is None or self._plan["done"] >= self._plan["steps"]:
            if not fresh or (image_step >= 0 and image_step != self._step):
                raise RuntimeError(f"decision at step {self._step} without new images (last rendered after step {image_step})")
            self._flush(state)
            self._now = (state52, images)
            attempts = self.client.max_attempts
            self.client.max_attempts = min(attempts, max(0, self.harness.MAX_DECISIONS - self.client.decisions))
            try:
                goal, steps, args = self.client.decide(self, state)
            finally:
                self.client.max_attempts = attempts
            self._plan = {"goal": goal, "steps": steps, "done": 0}; self._last = (goal, steps, args); decided = True
            if self.unexpected_contact_stop:
                pads = state.get("pad_force_N") if self._pad_forces else None; self._stops = []
                no = [s for s in ("left", "right") if (args.get("expect_touch") or {}).get(s) == "no"]
                self._watch = {"free": [(s, f) for s in no for f in FINGERS if pads and pads[s][f] <= 0], "arms": no if self.arm_lag_stop else []} if no else None
            self._seg = {"turn": self.client.turn, "step_start": self._step, "asked_steps": min(steps, 10 ** 6), "note": args.get("note")}
        command = self.adapter.compute_command(self._plan["goal"])
        self._plan["done"] += 1
        action = GoalAdapter.to_eef52(command)
        render_next = self._plan["done"] >= self._plan["steps"]
        with open(self.log_dir / f"steps_ep{self.episode:03d}.jsonl", "a") as f:
            f.write(json.dumps({"step": self._step, "turn": self.client.turn, "action": [round(float(v), 5) for v in action],
                                "state": [round(float(v), 5) for v in state52], "time_left_s": state["time_left_s"],
                                "images_fresh": fresh, "render_next": render_next, "decided": decided,
                                **({"pad_force_N": state.get("pad_force_N")} if self._pad_forces else {}),
                                **({"arm_joint_pos": arm_q["right"].round(4).tolist() + arm_q["left"].round(4).tolist()} if arm_q else {}),
                                **({"arm_joint_target": np.r_[self._arm(obs, 'arm_joint_target')['right'], self._arm(obs, 'arm_joint_target')['left']].round(4).tolist()}
                                   if "arm_joint_target" in obs else {}),
                                "robot_side_s": round(time.time() - t0, 3)}) + "\n")
        self._step += 1
        return action.astype(np.float32), render_next

    # ---- motion feedback
    def _feedback(self, state):
        if self._last is None:
            return None
        goal, steps, asked = self._last
        out = {"held_steps": min(steps, self._plan["done"]) if self._plan else steps}
        if self._stops:
            out["stopped_early"] = self._stops
        for i, side in enumerate(HANDS):
            p = goal[i * N:i * N + 3]; m = np.array([state[f"{side}_{k}"] for k in "xyz"])
            out[side] = {"commanded_xyz": [round(float(v), 4) for v in p], "measured_xyz": [round(float(v), 4) for v in m], "error_m": round(float(np.linalg.norm(p - m)), 4)}
            want = W.closures(side, goal[i * N + 6:(i + 1) * N])
            out[side]["closure_commanded_vs_measured"] = {f: [round(float(w), 2), state[f"{side}_grasp_{f}"]] for f, w in zip(FINGERS, want)}
        for side, d in self.adapter.feedback().items():
            out[side].update(d)
        return out

    def _flush(self, state=None):
        if self._seg is not None and self.client.started:
            self.client.post("/result", {"accepted": True, **self._seg, "step_end": self._step, "executed_steps": self._step - self._seg["step_start"],
                                         "state_after": state, "motion_feedback": self._feedback(state) if state else None})
        self._seg = None

    # ---- Unexpected contact
    def _check_touch(self, obs, state):
        """Stops a "no" hand at its first sensed new touch. The pad test is DexBench's; the arm test compares the arm joint targets HandsOn's native
        IK applied in the last step with the joints measured after it (EXT_HANDSON_ARM_JOINTS), where DexBench compares the joint targets of the
        last action sent with the measured joints."""
        H = self.harness; done, hits = self._plan["done"], {}; pads = state.get("pad_force_N") if self._pad_forces else None
        if pads:
            for s, f in self._watch["free"]:
                v = pads[s][f]
                if v > H.STOP_PAD_N and (s not in hits or v > hits[s][1]):
                    hits[s] = (f"{s}_{f} pad {v:.2f} N (it read 0 when the goal began)", v)
        q, target = self._arm(obs, "arm_joint_pos"), self._arm(obs, "arm_joint_target")
        if self.arm_lag_stop and done >= 3 and q is not None and target is not None:
            for s in ("left", "right"):
                if s in hits or s not in self._watch["arms"]:
                    continue
                lag = float(np.max(np.abs(target[s] - q[s])))
                if lag >= H.STOP_ARM_RAD:
                    hits[s] = (f"{s} arm held back: a joint {lag:.2f} rad behind its command", lag)
        if not hits:
            return
        for s in sorted(hits):
            self._stops.append({"hand": s, "at_step": done, "of_steps": self._plan["steps"], "why": hits[s][0]})
            print(f"[harness] {s} hand stopped early at step {done}: {hits[s][0]}", flush=True)
        self._watch = {"free": [(s, f) for s, f in self._watch["free"] if s not in hits], "arms": [s for s in self._watch["arms"] if s not in hits]}
        if not self._watch["free"] and not self._watch["arms"]:
            self._watch = None
        self._plan["goal"] = self._freeze(set(hits), state)
        if not any(self._moving(s) for s in HANDS if s not in self.adapter._frozen):
            self._plan["steps"] = min(self._plan["steps"], done + H.STOP_HOLD)
        for e in self._stops:
            e["then_held_steps"] = H.STOP_HOLD if self._plan["steps"] == done + H.STOP_HOLD else None

    def _freeze(self, sides, state):
        """The stopped hands' goal = their measured pose and the finger joint targets the ramp has now;
        their setpoints jump to the measured pose. No torso or head here. DexBench then also holds the stopped arm's joint targets; EEF52
        has no joint channel, so here the measured palm pose is what is held (HandsOn's IK keeps the arm on it)."""
        a = self.adapter; goal = np.array(self._plan["goal"], dtype=np.float64); last = a._last
        for i, s in enumerate(HANDS):
            if s not in sides:
                continue
            goal[i * N:i * N + 6] = [float(state[f"{s}_{k}"]) for k in EEF_AXES]
            if last is not None:
                goal[i * N + 6:(i + 1) * N] = last[i * PC + 7:(i + 1) * PC]
                p, R = a.m.grasp(s), a.m.palm_R[s]; last[i * PC:i * PC + 3] = p; last[i * PC + 3:i * PC + 7] = Rotation.from_matrix(R).as_quat()
            a.freeze(s, goal[i * N:i * N + 6], goal[i * N + 6:(i + 1) * N])
        return goal

    def _moving(self, s):
        a = self.adapter; last = a._last
        if last is None:
            return True
        i = HANDS.index(s); g = self._plan["goal"]
        return bool(np.linalg.norm(np.asarray(g[i * N:i * N + 3]) - last[i * PC:i * PC + 3]) > 1e-3
                    or angle_deg(Rotation.from_quat(last[i * PC + 3:i * PC + 7]).as_matrix(), matrix(s, *g[i * N + 3:i * N + 6])) > 0.5
                    or np.max(np.abs(np.asarray(g[i * N + 6:(i + 1) * N]) - last[i * PC + 7:(i + 1) * PC])) > 1e-3)
