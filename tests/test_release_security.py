"""Offline verification for the Python 3.12 model host."""
import base64
from email.message import Message
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import Request

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dexharness"))
import archive
import model_api
import signin


class SignInTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(cls.key.public_key()))
        cls.jwk["kid"] = "fixture"

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        conf = patch.dict(os.environ, {signin.CONF_ENV: folder.name})
        conf.start()
        self.addCleanup(conf.stop)
        self.claims = dict(iss=signin.ISSUER, sub="account", aud="registered", nonce="once",
                           exp=int(time.time()) + 300)

    def verify(self, **claims):
        token = jwt.encode(self.claims | claims, self.key, algorithm="RS256", headers={"kid": "fixture"})
        jwks = json.dumps({"keys": [self.jwk]}).encode()
        with patch.object(signin, "open_direct", return_value=io.BytesIO(jwks)) as fetch:
            subject = signin._identity(token, "registered", "once")
            self.assertEqual(fetch.call_args.args[0].full_url, signin.JWKS_URL)
            return subject

    def test_signed_identity(self):
        self.assertEqual(self.verify(), "account")
        for change in [dict(iss="different"), dict(aud="different"), dict(exp=1),
                       dict(nonce="different"), dict(azp="different"), dict(sub="")]:
            with self.subTest(change=change), self.assertRaises(signin.SignInError):
                self.verify(**change)

    def test_callback(self):
        callback = signin.REDIRECT_URI + "?state=pending&code=returned"
        self.assertEqual(signin.parse_callback(callback, "pending", "saved"), ("returned", "saved"))
        self.assertEqual(signin.parse_callback(callback + "&client_id=issued", "pending"), ("returned", "issued"))
        for address, client in [(callback, None), (callback + "&client_id=other", "saved"),
                                (callback + "&client_id=dynamic_agent_client", None),
                                (callback + "&state=second", "saved"),
                                (callback.replace("1455", "3456"), "saved"),
                                (callback.replace("pending", "old"), "saved")]:
            with self.subTest(address=address), self.assertRaises(signin.SignInError):
                signin.parse_callback(address, "pending", client)

    def test_expired_attempt(self):
        pending = signin.new_pending()
        pending["created_at"] -= 901
        with self.assertRaises(signin.SignInError):
            signin._complete("unused", pending)

    def test_failed_login_keeps_previous_record(self):
        path = signin._files()["cred"]
        signin._write_private(path, "{}")
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        reply = dict(access_token="dummy", refresh_token="dummy", expires_in=3600,
                     scope=signin.DIRECT_SCOPE)
        with patch.object(signin, "_post_form", return_value=reply), self.assertRaises(signin.SignInError):
            signin.exchange("code", "verifier", "registered", "once")
        self.assertEqual(path.read_text(), "{}")

    def test_logout_ends_use(self):
        saved = dict(client_id="fixture", subject="one", scopes=[signin.DIRECT_SCOPE], access_token="dummy",
                     refresh_token="dummy", expires_at=time.time() + 600)
        signin._write_private(signin._files()["cred"], json.dumps(saved))
        account = signin.SignIn()
        with patch.object(signin, "_post_form", return_value={}) as revoke:
            signin.logout()
            self.assertEqual(revoke.call_args.args[0], signin.REVOKE_URL)
        with self.assertRaises(signin.SignInError):
            account.token()
        with self.assertRaises(signin.SignInError):
            account.renew()

    def fixture(self, **fields):
        saved = dict(client_id="fixture", scopes=[signin.DIRECT_SCOPE], access_token="first",
                     refresh_token="fixture", expires_at=time.time() + 600)
        path = signin._files()["cred"]
        signin._write_private(path, json.dumps(saved | fields))
        return path

    def test_account_change_stops_requests(self):
        self.fixture(subject="one")
        account = signin.SignIn()
        self.fixture(subject="two", access_token="second")
        with patch.object(signin, "_post_form") as post:
            with self.assertRaises(signin.SignInError):
                account.token()
            with self.assertRaises(signin.SignInError):
                account.renew()
            post.assert_not_called()

    def test_private_files_required_at_use(self):
        path = self.fixture(subject="one")
        account = signin.SignIn()
        for target, private, public in [(path, 0o600, 0o644), (path.parent, 0o700, 0o755)]:
            target.chmod(public)
            try:
                with self.assertRaises(signin.SignInError):
                    signin.SignIn()
                with self.assertRaises(signin.SignInError):
                    account.token()
            finally:
                target.chmod(private)
        stored = path.rename(path.with_name("other"))
        path.symlink_to(stored)
        with self.assertRaises(signin.SignInError):
            account.token()

    def test_login_identifiers_are_private(self):
        for name in ("host", "client"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder, \
                    patch.dict(os.environ, {signin.CONF_ENV: folder}):
                path = signin._files()[name]
                other = Path(folder) / "other"
                signin._write_private(other, "fixture")
                path.symlink_to(other)
                with self.assertRaises(signin.SignInError):
                    signin.authorize_url(signin.new_pending())
                path.unlink()
                signin._write_private(path, "fixture")
                path.chmod(0o644)
                with self.assertRaises(signin.SignInError):
                    signin.authorize_url(signin.new_pending())

    def test_shared_refresh(self):
        self.fixture(subject="one")
        first, second = signin.SignIn(), signin.SignIn()
        response = dict(access_token="second", refresh_token="fresh", expires_in=3600)
        with patch.object(signin, "_post_form", return_value=response) as post:
            first.renew(rejected="first")
            self.assertEqual(second.token(), "second")
            self.assertEqual(post.call_count, 1)

    def test_verified_account_required(self):
        self.fixture()
        with self.assertRaises(signin.SignInError):
            signin.SignIn()

    def test_fixed_endpoint(self):
        client = model_api.Model(None, "fixture", "medium", "fixture")
        with patch.object(model_api, "open_direct") as send:
            client._open(b"{}", {})
            self.assertEqual(send.call_args.args[0].full_url, "https://api.openai.com/v1/responses")
        with self.assertRaises(signin.SignInError):
            signin.open_direct(Request("https://example.invalid"), timeout=1)
        self.assertIsNone(signin._NoRedirect().redirect_request(None, None, 302, "", {}, ""))

    def test_headers_and_errors(self):
        headers = Message()
        headers["X-Codex-Turn-State"] = "private"
        headers["X-Request-Id"] = "fixture"
        kept = model_api._kept(headers)
        self.assertEqual(kept, {"x-request-id": "fixture"})
        err = model_api.classify(429, {"message": "usage limit private"}, {})
        self.assertEqual(err.kind, "limit")
        self.assertNotIn("private", str(err))


class DexBenchTests(unittest.TestCase):
    def test_private_outputs_and_read_only_h3_starts(self):
        spec = importlib.util.spec_from_file_location("launcher", ROOT / "benchmarks/dexbench/run.py")
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        for task in ("l1", "h3"):
            with self.subTest(task=task):
                args = SimpleNamespace(image="fixture", task=task)
                target = Path("outputs/dexharness/current")
                cmd = launcher.docker_command(args, ROOT, ROOT / target, target, ROOT / "home",
                                              ROOT / "token", "fixture")
                binds = [value for value in cmd if value.startswith("type=bind,")]
                dst = f"{launcher.MOUNT}/outputs"
                self.assertFalse(any(v.split("dst=")[1].split(",")[0] == dst for v in binds))
                starts = [v for v in binds if f"dst={dst}/db_h3_inputs" in v]
                self.assertEqual(len(starts), int(task == "h3"))
                if starts:
                    self.assertEqual(starts[0],
                                     f"type=bind,src={ROOT}/outputs/db_h3_inputs,dst={dst}/db_h3_inputs,readonly")


class ArchiveTests(unittest.TestCase):
    def test_episode_relative_inputs(self):
        with tempfile.TemporaryDirectory(prefix="private-task-") as root:
            memory = archive.EpisodeMemory(root, policy="agent", episode_idx=0, env_id=0)
            block = dict(type="image", data=base64.b64encode(b"fixture").decode(), mimeType="image/jpeg")
            _, items = memory.record_prompt([block])
            listing = memory.call(archive.MEMORY_LIST_TOOL, {})
            self.assertNotIn(root, json.dumps([listing, items]))
            self.assertEqual(json.loads(listing[0]["text"])["workspace"], ".")
            self.assertIn('path="observations/000000/image_000.jpg"', items[0]["text"])
            self.assertTrue(items[1]["image_url"].endswith(block["data"]))


if __name__ == "__main__":
    unittest.main()
