"""Load the shared DexHarness decision loop and install HandsOn geometry tools."""
import argparse
import importlib.util
from pathlib import Path

CORE = Path(__file__).resolve().parents[3] / "dexharness"


def load():
    spec = importlib.util.spec_from_file_location("dex_host", CORE / "server.py")
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    from .calculators import install
    install(host)
    host.HARNESS.update(profile="extended")
    return host


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--ready", type=Path, required=True)
    args = parser.parse_args()
    host = load()
    host.HARNESS.update(offline=args.offline)
    if args.offline:
        from .diagnostic import scripted_reply
        host.SignIn = lambda: None
        host.Model.send = scripted_reply
    else:
        host.SignIn()
    with host.ThreadingHTTPServer(("127.0.0.1", 0), host.H) as server:
        tmp = args.ready.with_suffix(".tmp")
        tmp.write_text(str(server.server_port))
        tmp.replace(args.ready)
        server.serve_forever()


if __name__ == "__main__":
    main()
