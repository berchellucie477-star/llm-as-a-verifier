"""Example Python harness hook.

Point config at this callable:

    {
      "harness": {
        "kind": "python",
        "callable": "examples.qwen_callable:run_one"
      }
    }

Replace the body with whatever starts your agent (Qwen Code SDK, Claude
Code, Aider, mini-swe-agent, …). Return the trajectory as a string, or a
dict ``{"trace": ..., "stdout": ..., "meta": ...}``.
"""

from __future__ import annotations

import os
import subprocess


def run_one(*, problem: str, workdir: str, index: int, session_dir: str,
            env: dict) -> str:
    """One isolated attempt. ``workdir`` is already a fresh copy of the
    workspace template (if any). The process cwd should stay there."""
    cmd = env.get("HARNESS_CMD") or os.environ.get("HARNESS_CMD")
    if not cmd:
        # Default: Qwen Code non-interactive. Override with HARNESS_CMD.
        cmd = 'qwen --yolo -p {problem}'
    cmd = (cmd.replace("{problem}", problem)
              .replace("{workdir}", workdir)
              .replace("{index}", str(index)))
    proc = subprocess.run(
        cmd, shell=True, cwd=workdir, text=True, capture_output=True,
        env={**os.environ, **env, "HARNESS_PROBLEM": problem,
             "HARNESS_INDEX": str(index)},
        timeout=float(env.get("HARNESS_TIMEOUT", 3600)),
    )
    parts = [
        f"=== Agent attempt {index} ===",
        f"exit={proc.returncode}",
        "=== stdout ===",
        proc.stdout or "",
        "=== stderr ===",
        proc.stderr or "",
    ]
    return "\n".join(parts)
