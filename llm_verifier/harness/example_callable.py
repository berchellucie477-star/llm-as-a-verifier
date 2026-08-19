"""In-package callable you can point a config at without extra PYTHONPATH.

    "harness": {
      "kind": "python",
      "callable": "llm_verifier.harness.example_callable:run_one",
      "env": {"HARNESS_CMD": "qwen --yolo -p {problem}"}
    }
"""

from __future__ import annotations

import os
import subprocess
import time


def run_one(*, problem: str, workdir: str, index: int, session_dir: str,
            env: dict) -> str:
    cmd = env.get("HARNESS_CMD") or os.environ.get("HARNESS_CMD")
    if not cmd:
        cmd = "qwen --yolo -p {problem}"
    cmd = (cmd.replace("{problem}", problem)
              .replace("{workdir}", workdir)
              .replace("{index}", str(index)))
    proc = subprocess.run(
        cmd, shell=True, cwd=workdir, text=True, capture_output=True,
        env={**os.environ, **env, "HARNESS_PROBLEM": problem,
             "HARNESS_INDEX": str(index)},
        timeout=float(env.get("HARNESS_TIMEOUT", 3600)),
    )
    return (
        f"=== Agent attempt {index} ===\n"
        f"exit={proc.returncode}\n"
        f"=== stdout ===\n{proc.stdout or ''}\n"
        f"=== stderr ===\n{proc.stderr or ''}\n"
    )


def echo_one(*, problem: str, workdir: str, index: int, session_dir: str,
             env: dict) -> dict:
    """Built-in fake agent for ``kind=python`` — no external CLI required."""
    del session_dir, env
    time.sleep(0.05)
    failed = index == 0
    if failed:
        body = (
            "[Command] python -m pytest -q\n"
            "[Output] FAILED tests/test_app.py::test_ok\n"
            "E      AssertionError\n"
            "=== Agent Step 2 ===\n"
            "[Command] cat /tmp/out.txt\n"
            "[Output] missing\n"
        )
    else:
        body = (
            "[Command] python -m pytest -q\n"
            "[Output] 3 passed in 0.04s\n"
            "=== Agent Step 2 ===\n"
            "[Command] cat /tmp/out.txt\n"
            "[Output] done\n"
        )
    trace = (
        f"=== Agent Step 1 ===\n"
        f"Task: {problem[:240]}\n"
        f"{body}"
    )
    with open(os.path.join(workdir, "trace.txt"), "w", encoding="utf-8") as f:
        f.write(trace)
    return {
        "trace": trace,
        "ok": not failed,
        "exit_code": 1 if failed else 0,
    }
