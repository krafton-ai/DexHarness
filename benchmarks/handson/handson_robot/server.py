"""Serve one HandsOn episode over OpenPI. Model calls stay in the host process."""
from __future__ import annotations

import argparse
import asyncio
import hmac
from http import HTTPStatus
import json
import os
import time
import traceback
from pathlib import Path

import websockets
from websockets.legacy.server import serve
from openpi_client import msgpack_numpy

from .policy import HarnessPolicy
from .stops import add_arm_lag_options


class Served:
    def __init__(self, policy: HarnessPolicy):
        self.policy = policy; self.busy = False

    def metadata(self):
        p = self.policy
        return {"harness": p.harness.NAME, "robot_side": p.robot_side, "action_dim": 52, "action_horizon": 1, "render_on_request": True,
                "profile": p.profile, "pad_forces_wanted": p._pad_forces,
                "unexpected_contact_stop": p.unexpected_contact_stop, "arm_lag_stop": p.arm_lag_stop}

    def infer(self, obs, first):
        if first:
            self.policy.start_episode(str(obs.get("prompt", "")))
        action, render_next = self.policy.step(obs)
        return {"actions": action[None, :], "render_next": bool(render_next)}


def authorize_request(headers, key):
    auth = headers.get_all("Authorization")
    if (len(auth) != 1 or not auth[0].isascii() or not key
            or not hmac.compare_digest(auth[0], "Api-Key " + key)):
        return HTTPStatus.UNAUTHORIZED, [], b"Policy authentication required\n"
    return None


async def handler(ws, served: Served):
    if served.busy:
        await ws.close(code=1013, reason="one episode at a time"); return
    served.busy = True; first = True; t_conn = time.time(); n = 0
    print(f"[server] connection from {ws.remote_address}", flush=True)
    try:
        await ws.send(msgpack_numpy.packb(served.metadata()))
        async for message in ws:
            obs = msgpack_numpy.unpackb(message)
            try:
                out = await asyncio.to_thread(served.infer, obs, first)
            except Exception:
                traceback.print_exc()
                await ws.close(code=1011, reason="robot side failed"); break
            first = False; n += 1
            await ws.send(msgpack_numpy.packb(out))
    except websockets.ConnectionClosed as e:
        print(f"[server] connection closed: {e}", flush=True)
    finally:
        print(f"[server] episode over after {n} requests, {time.time() - t_conn:.0f} s", flush=True)
        await asyncio.to_thread(served.policy.end_episode)
        served.busy = False


async def main(args):
    policy = HarnessPolicy(args.harness, server_url=args.server_url, token_file=args.token_file, run_name=args.run_name, log_dir=args.log_dir,
                           max_attempts=args.max_attempts, profile=args.profile, disable_arm_lag_stop=args.disable_arm_lag_stop)
    served = Served(policy)
    print(f"[server] {policy.harness.NAME} (robot side {policy.robot_side}) on 127.0.0.1:{args.port}", flush=True)
    key = Path(args.policy_key_file).read_text().strip()
    async def authenticate(path, headers):
        return authorize_request(headers, key)

    async with serve(lambda ws: handler(ws, served), "127.0.0.1", args.port,
                     process_request=authenticate, origins=[None], compression=None,
                     max_size=64 * 1024 * 1024, max_queue=2,
                     ping_interval=args.ping_interval, ping_timeout=args.ping_timeout) as server:
        info = {"pid": os.getpid(), "port": server.sockets[0].getsockname()[1], **served.metadata()}
        Path(args.log_dir, "server.json").write_text(json.dumps(info))
        await asyncio.Future()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--server-url", required=True); ap.add_argument("--token-file", required=True)
    ap.add_argument("--policy-key-file", required=True)
    ap.add_argument("--run-name", default="handson"); ap.add_argument("--log-dir", required=True)
    ap.add_argument("--profile", choices=("extended",))
    add_arm_lag_options(ap)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--ping-interval", type=float, default=20.0); ap.add_argument("--ping-timeout", type=float, default=60.0)
    asyncio.run(main(ap.parse_args()))
