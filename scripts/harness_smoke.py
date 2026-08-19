#!/usr/bin/env python3
"""Smoke the harness adapter on a real Terminal-Bench 2.1 swing task.

Loads mini-swe-agent trajectories from data/, writes them as replay traces,
and ranks them with the live verifier (needs .env: OPENAI_BASE_URL + key).

    python scripts/harness_smoke.py
    python scripts/harness_smoke.py --task kv-store-grpc --n 3 --model deepseek-v4-flash
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from llm_verifier.fine_grained_reward import load_dotenv  # noqa: E402
from llm_verifier.harness.config import AdapterConfig, HarnessConfig, VerifierConfig  # noqa: E402
from llm_verifier.harness.engine import run_session  # noqa: E402
from llm_verifier.harness.store import SessionStore  # noqa: E402
from llm_verifier.loaders import load_terminal  # noqa: E402

load_dotenv(ROOT)

DEFAULT_AGENT_DIR = (
    "data/terminal_bench_2.1_trajs/mini-swe-agent_deepseek-v4-flash"
)
DEFAULT_TASK = "kv-store-grpc"


def _load_tasks(agent_dir: str):
    return load_terminal({"agent_dir": agent_dir}, ROOT)[0]


def _pick_task(tasks: dict, name: str | None, n: int):
    if name:
        if name not in tasks:
            raise SystemExit(f"unknown task {name!r}. have: {sorted(tasks)[:12]}...")
        trials = tasks[name][:n]
        return name, trials
    # Shortest swing task with mixed rewards among the first n trials.
    best = None
    for task_name, trials in tasks.items():
        chunk = trials[:n]
        if len(chunk) < n:
            continue
        rewards = [t["reward"] for t in chunk]
        if len(set(rewards)) < 2:
            continue
        size = sum(len(t["trace"]) for t in chunk)
        cand = (size, task_name, chunk)
        if best is None or cand < best:
            best = cand
    if best is None:
        raise SystemExit("no swing task with mixed rewards in the first N trials")
    return best[1], best[2]


def _write_traces(trials, dest: str) -> list:
    os.makedirs(dest, exist_ok=True)
    paths = []
    for i, trial in enumerate(trials):
        path = os.path.join(dest, f"{i}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(trial["trace"] if trial["trace"].endswith("\n")
                    else trial["trace"] + "\n")
        paths.append(path)
    return paths


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--model", default=os.environ.get("OPENAI_MODEL") or "deepseek-v4-flash")
    p.add_argument("--agent-dir", default=DEFAULT_AGENT_DIR)
    p.add_argument("--runs-dir", default=os.path.join(ROOT, "harness_runs"))
    p.add_argument("--n-evaluations", type=int, default=1)
    p.add_argument("--pivots", type=int, default=1)
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--list-models", action="store_true")
    args = p.parse_args(argv)

    if args.list_models:
        from openai import OpenAI
        base = os.environ.get("OPENAI_BASE_URL")
        key = os.environ.get("OPENAI_API_KEY")
        if not base or not key:
            print("need OPENAI_BASE_URL and OPENAI_API_KEY", file=sys.stderr)
            return 2
        client = OpenAI(base_url=base, api_key=key, timeout=30)
        names = [m.id for m in client.models.list().data]
        print("models:", ", ".join(names[:30]))
        print("base:", base)
        print("prefill:", os.environ.get("LLM_VERIFIER_PREFILL"))
        return 0

    tasks = _load_tasks(args.agent_dir)
    name, trials = _pick_task(tasks, args.task, args.n)
    rewards = [t["reward"] for t in trials]
    print(f"task     {name}")
    print(f"trials   {len(trials)}  rewards={rewards}")
    print(f"model    {args.model}")
    print(f"base     {os.environ.get('OPENAI_BASE_URL')}")
    print(f"prefill  {os.environ.get('LLM_VERIFIER_PREFILL')}")
    print(f"chars    {[len(t['trace']) for t in trials]}")

    traces_dir = tempfile.mkdtemp(prefix=f"tb-{name}-")
    _write_traces(trials, traces_dir)
    cfg = AdapterConfig(
        problem=trials[0]["problem"],
        n=len(trials),
        harness=HarnessConfig(kind="replay", traces_dir=traces_dir),
        verifier=VerifierConfig(
            model=args.model,
            criteria_file="terminal_bench",
            n_evaluations=args.n_evaluations,
            pivots=args.pivots,
            max_workers=args.max_workers,
            skip=False,
        ),
    )
    cfg.validate()
    store = SessionStore(args.runs_dir)
    print(f"session  {store.id}")
    print(f"dir      {store.dir}")
    snap = run_session(cfg, store)
    result = snap.get("result") or {}
    stats = snap.get("stats") or {}
    status = snap.get("status") or {}
    picked = result.get("index")
    gt = None if picked is None else rewards[picked]
    summary = {
        "id": store.id,
        "state": status.get("state"),
        "task": name,
        "rewards": rewards,
        "selected": picked,
        "selected_reward": gt,
        "oracle_pass": bool(gt) if gt is not None else None,
        "scores": result.get("scores"),
        "n_comparisons": result.get("n_comparisons"),
        "skipped": result.get("skipped"),
        "reason": result.get("reason"),
        "stats": {
            "verify_sec": stats.get("verify_sec"),
            "wall_sec": stats.get("wall_sec"),
            "token_usage": stats.get("token_usage"),
        },
    }
    print(json.dumps(summary, indent=2))
    if status.get("state") != "done" or result.get("skipped"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
