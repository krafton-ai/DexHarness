"""Sign in with ChatGPT: the person's ChatGPT plan pays for the model.

OpenAI's preview lets an app sign in with a ChatGPT account and call the public Responses
API on the plan's usage (developers.openai.com/siwc/token-sharing-open-source/sign-in).
Adapted from pi (packages/ai/src/auth/oauth/openai-chatgpt.ts, MIT; see NOTICE.md in the
repository root). The sign-in is kept in ~/.config/dex-harness/ (folder 0700, files 0600). An
episode never writes a token into its record."""

from __future__ import annotations

import base64
import contextlib
import getpass
import hashlib
import http.server
import json
import os
import queue
import secrets
import select
import stat
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

AUTHORIZE_URL = "https://auth.openai.com/api/accounts/authorize"
TOKEN_URL = "https://auth.openai.com/api/accounts/oauth/token"
ISSUER = "https://auth.openai.com"
JWKS_URL = ISSUER + "/.well-known/jwks.json"
REVOKE_URL = ISSUER + "/api/accounts/oauth/revoke"
RESOURCE = "https://api.openai.com/v1"
CALLBACK_PORT = 1455
CALLBACK_PATH = "/auth/callback"
REDIRECT_URI = f"http://127.0.0.1:{CALLBACK_PORT}{CALLBACK_PATH}"
DIRECT_SCOPE = "chatgpt.tokens.use.direct"
SCOPE = f"openid profile email offline_access resource.invoke {DIRECT_SCOPE}"
APP_NAME = "Dex Harness"
#: A token is renewed this long before it runs out, so no request starts with one about to.
MARGIN_S = 180
CONF_ENV = "DEX_HARNESS_SIGNIN"


def conf() -> Path:
    return Path(os.environ.get(CONF_ENV) or "~/.config/dex-harness").expanduser()


def _files() -> dict[str, Path]:
    c = conf()
    return {
        "cred": c / "chatgpt-signin.json",
        "pending": c / "pending-login.json",
        "host": c / "host-id",
        "client": c / "client-id",
        "lock": c / "chatgpt-signin.lock",
    }


class SignInError(Exception):
    """The sign-in is missing or no longer accepted: the person has to sign in again."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_direct(request: urllib.request.Request, *, timeout: int):
    """Send only to this client's fixed HTTPS endpoints, never via a redirect."""
    if request.full_url not in {TOKEN_URL, REVOKE_URL, JWKS_URL, RESOURCE + "/responses"}:
        raise SignInError("Unrecognized destination for this sign-in")
    return urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout)


# ------------------------------------------------------------------- files


def _private_dir(directory: Path) -> None:
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise SignInError("Choose your own private sign-in directory with permissions 0700")


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _read_private(path: Path) -> str | None:
    try:
        _private_dir(path.parent)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise SignInError("Use your own private sign-in file with permissions 0600")
            return stream.read()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise SignInError("Cannot open a private sign-in file") from exc


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(_read_private(path) or "null")
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


@contextlib.contextmanager
def _locked() -> Iterator[None]:
    """One renewal at a time across processes: the refresh token changes at each renewal, so
    two runs on one machine renewing at once would leave one of them with a dead token."""
    path = _files()["lock"]
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private_dir(path.parent)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        if os.name == "posix":
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def host_id() -> str:
    """This machine for OpenAI (an "agent host"); kept across sign-outs."""
    path = _files()["host"]
    value = _read_private(path)
    if value is None:
        value = str(uuid.uuid4())
        _write_private(path, value + "\n")
    return f"urn:uuid:{value.strip().lower()}"


def _client_id() -> str | None:
    return (_read_private(_files()["client"]) or "").strip() or None


# ------------------------------------------------------------------- sign in


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def new_pending() -> dict[str, Any]:
    verifier = _b64url(secrets.token_bytes(32))
    return {
        "verifier": verifier,
        "challenge": _b64url(hashlib.sha256(verifier.encode()).digest()),
        "state": _b64url(secrets.token_bytes(32)),
        "nonce": _b64url(secrets.token_bytes(32)),
        "client_id": _client_id(),
        "created_at": time.time(),
    }


def authorize_url(pending: dict[str, Any]) -> str:
    client_id = pending["client_id"]
    params = {"client_id": client_id or "dynamic_agent_client"}
    if not client_id:
        params["agent_name_hint"] = APP_NAME  # the first registration only
    params |= {
        "ext_agent_host_id": host_id(),
        "response_type": "code",
        "redirect_uri": REDIRECT_URI,
        "resource": RESOURCE,
        "scope": SCOPE,
        "state": pending["state"],
        "code_challenge": pending["challenge"],
        "code_challenge_method": "S256",
        "nonce": pending["nonce"],
    }
    return f"{AUTHORIZE_URL}?{urllib.parse.urlencode(params)}"


def parse_callback(url: str, state: str, issued_id: str | None = None) -> tuple[str, str]:
    """The code and the issued client id, from the address the browser was sent to."""
    url = url.strip().strip("'\"")
    if not url.startswith("http"):
        url = "http://" + url  # a phone's browser may hide the scheme
    parts = urllib.parse.urlsplit(url)
    if (parts.scheme != "http" or parts.netloc != f"127.0.0.1:{CALLBACK_PORT}"
            or parts.path != CALLBACK_PATH or parts.fragment):
        raise SignInError(f"the address does not start with {REDIRECT_URI}")
    pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    q = dict(pairs)
    if len(q) != len(pairs):
        raise SignInError("Repeated sign-in parameter")
    if q.get("state") != state:
        raise SignInError("the address is from another sign-in attempt: sign in again")
    if "error" in q:
        raise SignInError("OpenAI refused the sign-in")
    code, client_id = q.get("code"), q.get("client_id", issued_id)
    if issued_id and issued_id != client_id:
        raise SignInError("Client ID changed during reauthorization")
    if not code or not client_id or client_id == "dynamic_agent_client":
        raise SignInError("the address has no code or client id: paste all of it")
    return code, client_id


def _post_form(url: str, fields: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=urllib.parse.urlencode(fields).encode(),
        headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with open_direct(req, timeout=60) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        e.close()
        if e.code in (400, 401, 403):
            raise SignInError(f"OpenAI refused the token request ({e.code})") from None
        raise OSError(f"OpenAI token request failed ({e.code})") from None
    return json.loads(body) if body.strip() else {}


def _credential(token: dict[str, Any], client_id: str, old: dict[str, Any] | None = None) -> dict:
    for field in ("access_token", "refresh_token"):
        if not isinstance(token.get(field), str) or not token[field].strip():
            raise SignInError(f"OpenAI's answer has no {field}")
    expires_in = token.get("expires_in")
    if isinstance(expires_in, bool) or not isinstance(expires_in, int | float) or expires_in <= 0:
        raise SignInError("OpenAI's answer has no valid expires_in")
    scope = token.get("scope")
    scopes = scope.split() if isinstance(scope, str) else list((old or {}).get("scopes") or [])
    cred: dict[str, Any] = {
        "client_id": client_id,
        "access_token": token["access_token"],
        "refresh_token": token["refresh_token"],
        "expires_at": time.time() + float(expires_in) - MARGIN_S,
        "scopes": scopes,
        "saved_at": time.time(),
    }
    return cred


def _identity(encoded: str, client_id: str, nonce: str) -> str:
    """Verify a fresh sign-in before replacing any stored credentials."""
    try:
        import jwt
        from jwt.algorithms import RSAAlgorithm
    except ImportError:
        raise SignInError("Install PyJWT[crypto] in the model host environment") from None
    if not encoded or not nonce:
        raise SignInError("Missing sign-in identity or nonce")
    try:
        kid = jwt.get_unverified_header(encoded)["kid"]
        with open_direct(urllib.request.Request(JWKS_URL), timeout=30) as res:
            keys = json.load(res)["keys"]
        key, = (k for k in keys if k.get("kid") == kid and k.get("kty") == "RSA"
                and k.get("use", "sig") == "sig" and k.get("alg", "RS256") == "RS256")
        claims = jwt.decode(encoded, RSAAlgorithm.from_jwk(json.dumps(key)),
                            algorithms=["RS256"], audience=client_id, issuer=ISSUER,
                            options={"require": ["exp", "sub", "nonce", "aud", "iss"]})
        if not claims["sub"] or claims["nonce"] != nonce or claims.get("azp", client_id) != client_id:
            raise ValueError
        return claims["sub"]
    except (jwt.PyJWTError, KeyError, TypeError, ValueError, OSError, AttributeError):
        raise SignInError("Could not verify the OpenAI sign-in identity") from None


def exchange(code: str, verifier: str, client_id: str, nonce: str) -> dict[str, Any]:
    token = _post_form(
        TOKEN_URL,
        {
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": REDIRECT_URI,
            "resource": RESOURCE,
        },
    )
    cred = _credential(token, client_id)
    cred["subject"] = _identity(token.get("id_token"), client_id, nonce)
    if DIRECT_SCOPE not in cred["scopes"]:
        raise SignInError(
            "this ChatGPT account or plan does not allow apps to use its usage "
            f"(no {DIRECT_SCOPE} in the grant)"
        )
    with _locked():
        _write_private(_files()["cred"], json.dumps(cred))
        _write_private(_files()["client"], client_id + "\n")
    return cred


class _Callback(http.server.BaseHTTPRequestHandler):
    sink: queue.Queue[str]

    def do_GET(self) -> None:  # noqa: N802
        if urllib.parse.urlsplit(self.path).path != CALLBACK_PATH:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"<p>Return to the terminal to check sign-in.</p>")
        self.sink.put(f"http://127.0.0.1:{CALLBACK_PORT}{self.path}")

    def log_message(self, *_: Any) -> None:
        pass


def login() -> dict[str, Any]:
    """In a terminal: the browser on this machine answers by itself, another one's
    address is pasted."""
    pending = new_pending()
    sink: queue.Queue[str] = queue.Queue()
    server = None
    try:
        handler = type("Handler", (_Callback,), {"sink": sink})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", CALLBACK_PORT), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    except OSError:
        print(f"(port {CALLBACK_PORT} is taken, so only a pasted address is taken)")
    print("Open this address in a browser and sign in with your ChatGPT account:\n")
    print(authorize_url(pending))
    print(
        "\nA browser on this machine finishes by itself. On another machine or a phone the "
        f"browser ends on an address that does not load ({REDIRECT_URI}?code=...): copy all "
        "of it and paste it here."
    )

    # Restore terminal echo even if the browser completes while the terminal is idle.
    import termios
    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    hidden = termios.tcgetattr(fd)
    hidden[3] &= ~termios.ECHO
    try:
        termios.tcsetattr(fd, termios.TCSANOW, hidden)
        while True:
            if time.time() - pending["created_at"] > 900:
                raise SignInError("Sign-in expired. Start a new sign-in.")
            try:
                url = sink.get_nowait()
                break
            except queue.Empty:
                if select.select([sys.stdin], [], [], 0.2)[0]:
                    url = sys.stdin.readline().strip()
                    break
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, previous)
        if server:
            server.shutdown()
            server.server_close()
    return _complete(url, pending)


def login_url() -> str:
    """The first of two steps, for when no terminal is at hand."""
    pending = new_pending()
    _write_private(_files()["pending"], json.dumps(pending))
    return authorize_url(pending)


def _complete(url: str, pending: dict[str, Any]) -> dict[str, Any]:
    if time.time() - float(pending["created_at"]) > 15 * 60:
        raise SignInError("Sign-in expired. Start a new sign-in.")
    code, client_id = parse_callback(url, pending["state"], pending.get("client_id"))
    return exchange(code, pending["verifier"], client_id, pending["nonce"])


def finish(url: str) -> dict[str, Any]:
    pending = _read(_files()["pending"])
    if not pending:
        raise SignInError("start with: python login.py --url")
    try:
        return _complete(url, pending)
    finally:
        _files()["pending"].unlink(missing_ok=True)


def logout() -> str:
    """The sign-in revoked at OpenAI if it can be, and removed here in any case."""
    with _locked():
        cred = _read(_files()["cred"])
        _files()["pending"].unlink(missing_ok=True)
        _files()["cred"].unlink(missing_ok=True)
    if not cred:
        return "not signed in"
    try:
        _post_form(REVOKE_URL, {"token": cred["refresh_token"], "token_type_hint": "refresh_token",
                                "client_id": cred["client_id"]})
    except (OSError, ValueError, SignInError, KeyError):
        return "Signed out locally. Remote revocation could not be confirmed."
    return "Signed out locally. OpenAI accepted the revocation request."


# ------------------------------------------------------------------- use


class SignIn:
    """The access token for each request, renewed when it is about to run out."""

    def __init__(self) -> None:
        with _locked():
            cred = _read(_files()["cred"])
            if not cred:
                raise SignInError("not signed in with ChatGPT on this machine: python login.py")
            if DIRECT_SCOPE not in (cred.get("scopes") or []):
                raise SignInError(f"the saved sign-in has no {DIRECT_SCOPE}: sign in again")
            if not cred.get("subject"):
                raise SignInError("the saved sign-in has no verified account: sign in again")
        self.cred = cred
        self._lock = threading.Lock()

    def _current(self) -> dict[str, Any]:
        saved = _read(_files()["cred"])
        if not saved or (saved.get("client_id"), saved.get("subject")) != (
                self.cred.get("client_id"), self.cred.get("subject")):
            raise SignInError("Sign-in changed during the episode")
        if DIRECT_SCOPE not in (saved.get("scopes") or []):
            raise SignInError("ChatGPT plan access is no longer authorized")
        return saved

    def token(self) -> str:
        with self._lock:
            self.cred = self._current()
            if time.time() >= float(self.cred["expires_at"]):
                self.renew()
            return str(self.cred["access_token"])

    def renew(self, rejected: str | None = None) -> None:
        """A new access token. ``rejected``: the one the API just refused, renewed even if
        its time is not up."""
        with _locked():
            # another run on this machine may have renewed it already
            saved = self._current()
            fresh = time.time() < float(saved["expires_at"])
            if fresh and saved["access_token"] != rejected:
                self.cred = saved
                return
            token = _post_form(
                TOKEN_URL,
                {
                    "grant_type": "refresh_token",
                    "client_id": saved["client_id"],
                    "refresh_token": saved["refresh_token"],
                    "resource": RESOURCE,
                },
            )
            renewed = _credential(token, saved["client_id"], saved)
            if DIRECT_SCOPE not in renewed["scopes"]:
                raise SignInError("ChatGPT plan access is no longer authorized")
            renewed["subject"] = saved["subject"]
            self.cred = renewed
            _write_private(_files()["cred"], json.dumps(self.cred))


def main(cmd: str, url: bool = False, finish_pending: bool = False) -> None:
    """``python login.py [--url | --finish | --logout]``."""
    try:
        if cmd == "logout":
            print(logout())
            return
        if url:
            print("1) Open this address in any browser and sign in:\n")
            print(login_url())
            print(
                f"\n2) The browser ends on {REDIRECT_URI}?code=... and cannot load it. Copy all "
                "of the address and within 15 minutes run:\n\n"
                "   python login.py --finish\n"
            )
            return
        if finish_pending:
            answer = getpass.getpass("Callback address (hidden): ") if sys.stdin.isatty() else sys.stdin.readline()
            finish(answer.strip())
        elif sys.stdin.isatty():
            login()
        else:
            raise SignInError("no terminal here: use --url, then --finish")
    except SignInError as exc:
        raise SystemExit(str(exc)) from None
    except (OSError, ValueError, EOFError):
        raise SystemExit("Sign-in failed. Check your connection, callback and configuration.") from None
    print(f"signed in; kept in {conf()} (readable by you only)")
