"""Sign in with ChatGPT for this harness, once per machine: python login.py [--url | --finish | --logout]

In a terminal it prints an address to open in a browser; a browser on this machine finishes by itself, one elsewhere ends on an
address that does not load, which is pasted back. Without a terminal: --url, then --finish with the address on standard input within 15 minutes.
The sign-in is kept where the server looks for it: settings.json's signin_home (~/.config/dex-harness when it is not set), or
$DEX_HARNESS_SIGNIN; readable by you only. --logout asks OpenAI to revoke it
and removes it here."""
import argparse, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
import signin  # noqa: E402

a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
g = a.add_mutually_exclusive_group()
g.add_argument("--url", action="store_true", help="only print the address to open (first of two steps)")
g.add_argument("--finish", action="store_true", help="read the callback address privately from the terminal or stdin")
g.add_argument("--logout", action="store_true", help="revoke and remove the sign-in")
x = a.parse_args()
if not os.environ.get(signin.CONF_ENV):
    from settings import S
    os.environ[signin.CONF_ENV] = S.get("signin_home") or "~/.config/dex-harness"
signin.main("logout" if x.logout else "login", url=x.url, finish_pending=x.finish)
