"""CLI: python -m llm_verifier.harness {serve,run,demo,list,show}."""

from __future__ import annotations

import argparse
import json
import os
import sys

from llm_verifier.fine_grained_reward import load_dotenv
from llm_verifier.harness.config import (
    AdapterConfig,
    HarnessConfig,
    echo_demo_config,
    load_config,
)
from llm_verifier.harness.engine import run_session
from llm_verifier.harness.store import SessionStore


def _root(args) -> str:
    return os.path.abspath(args.runs_dir or os.path.join(os.getcwd(), "harness_runs"))


def _apply_overrides(cfg: AdapterConfig, args) -> AdapterConfig:
    if args.problem:
        cfg.problem = args.problem
    if args.n:
        cfg.n = args.n
    if args.model:
        cfg.verifier.model = args.model
    if getattr(args, "skip_verify", False):
        cfg.verifier.skip = True
    elif getattr(args, "verify", False):
        cfg.verifier.skip = False
    if args.command:
        cfg.harness.kind = "subprocess"
        cfg.harness.command = [p for p in args.command if p != "--"]
    cfg.validate()
    return cfg


def cmd_serve(args):
    from llm_verifier.harness.server import serve
    httpd = serve(_root(args), host=args.host, port=args.port,
                  open_browser=args.open)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
        httpd.shutdown()
    return 0


def cmd_run(args):
    if args.demo:
        cfg = echo_demo_config(n=args.n or 3, skip_verify=True)
    elif args.config:
        cfg = load_config(args.config)
    elif args.command and (args.problem or "").strip():
        cfg = AdapterConfig(
            problem=args.problem,
            n=args.n or 3,
            harness=HarnessConfig(
                kind="subprocess",
                command=[p for p in args.command if p != "--"],
            ),
        )
        cfg.validate()
        args.command = None
    else:
        print("need --config PATH, --demo, or --problem with --command",
              file=sys.stderr)
        return 2
    cfg = _apply_overrides(cfg, args)
    store = SessionStore(_root(args))
    print(f"session {store.id}")
    print(f"dir     {store.dir}")
    snap = run_session(cfg, store)
    result = snap.get("result") or {}
    stats = snap.get("stats") or {}
    print(json.dumps({
        "id": store.id,
        "state": (snap.get("status") or {}).get("state"),
        "selected": result.get("index"),
        "skipped": result.get("skipped"),
        "scores": result.get("scores"),
        "stats": stats,
    }, indent=2))
    if args.serve:
        from llm_verifier.harness.server import serve
        httpd = serve(_root(args), host=args.host, port=args.port,
                      open_browser=args.open)
        print(f"open {store.id} in the UI")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
            httpd.shutdown()
    return 0 if (snap.get("status") or {}).get("state") == "done" else 1


def cmd_list(args):
    rows = SessionStore.list_sessions(_root(args))
    if not rows:
        print("(no sessions)")
        return 0
    for row in rows:
        print(f"{row['id']:28s}  {(row.get('state') or '-'):8s}  "
              f"n={row.get('n')}  pick={row.get('selected')}  "
              f"{(row.get('problem_preview') or '')[:60]}")
    return 0


def cmd_show(args):
    try:
        store = SessionStore(_root(args), args.session, create=False)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    if not os.path.isdir(store.dir):
        print(f"unknown session {args.session}", file=sys.stderr)
        return 2
    print(json.dumps(store.snapshot(), indent=2, ensure_ascii=False))
    return 0


def cmd_demo(args):
    args.demo = True
    args.config = None
    args.command = None
    args.skip_verify = not args.verify
    args.serve = not args.no_serve
    if getattr(args, "n", None) is None:
        args.n = 3
    return cmd_run(args)


def _add_run_flags(p, *, demo: bool = False):
    p.add_argument("--problem")
    p.add_argument("--n", type=int, default=3 if demo else None)
    p.add_argument("--model")
    p.add_argument("--verify", action="store_true",
                   help="call llm_verifier.select (needs an API key)")
    p.add_argument("--skip-verify", action="store_true",
                   help="collect traces only, do not rank")
    p.add_argument("--serve", action="store_true",
                   help="open the UI after the run")
    p.add_argument("--no-serve", action="store_true",
                   help="do not start the UI (useful for scripts)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m llm_verifier.harness",
        description="Best-of-N adapter for any agent harness + local UI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_root(sp):
        sp.add_argument("--runs-dir", default=os.environ.get("HARNESS_RUNS_DIR"),
                        help="session root (default: ./harness_runs)")

    s = sub.add_parser("serve", help="local UI on localhost (no JS build)")
    add_root(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--open", action="store_true")
    s.set_defaults(func=cmd_serve)

    r = sub.add_parser("run", help="run N isolated harness attempts, then rank")
    add_root(r)
    r.add_argument("--config", "-c")
    r.add_argument("--demo", action="store_true",
                   help="built-in fake harness (no external CLI)")
    _add_run_flags(r)
    r.add_argument("--command", nargs=argparse.REMAINDER,
                   help="harness CLI; put this last. Placeholders: "
                        "{problem} {problem_file} {workdir} {index}")
    r.set_defaults(func=cmd_run)

    d = sub.add_parser("demo", help="echo harness + UI, no API key required")
    add_root(d)
    _add_run_flags(d, demo=True)
    d.set_defaults(func=cmd_demo)

    l = sub.add_parser("list", help="list sessions on disk")
    add_root(l)
    l.set_defaults(func=cmd_list)

    sh = sub.add_parser("show", help="print one session snapshot as JSON")
    add_root(sh)
    sh.add_argument("session")
    sh.set_defaults(func=cmd_show)
    return p


def main(argv=None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
