"""JSON config for the harness adapter."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any


DEFAULT_CRITERIA = {
    "tests": (
        "Did the agent run tests or a verifier command, and does the last "
        "observed tool output show a pass? Trust tool output, not narration. "
        "Score low if success is only claimed."
    ),
    "scope": (
        "Did edits address the requested files and behavior, not a lookalike "
        "task? Score low for unrelated refactors."
    ),
    "errors": (
        "Are there unresolved errors at the end (traceback, non-zero exit, "
        "missing files)? Score high only if later steps cleared them."
    ),
}

DEFAULT_NOTE = (
    "Trust observed tool output as ground truth. Do NOT trust the agent's "
    "self-assessment or claims of success."
)


@dataclass
class HarnessConfig:
    """How to produce one candidate trajectory.

    ``kind``:
      * ``subprocess`` — run ``command`` in an isolated workdir (any CLI).
      * ``python`` — call ``module:function`` that returns a trace string.
      * ``replay`` — rank traces already on disk (no harness launch).
    """

    kind: str = "subprocess"
    command: Any = field(default_factory=list)  # list[str] or str
    callable: str = ""
    traces: list = field(default_factory=list)
    traces_dir: str = ""
    env: dict = field(default_factory=dict)
    timeout_sec: float = 3600.0
    parallel: int = 1
    workspace_template: str = ""
    extra_files: dict = field(default_factory=dict)
    trace_globs: list = field(default_factory=lambda: [
        "trace.txt", "transcript.md", "transcript.json", "trajectory.json",
    ])
    include_stdout: bool = True
    include_stderr: bool = True


@dataclass
class VerifierConfig:
    model: str = ""
    criteria: dict = field(default_factory=dict)
    criteria_file: str = ""
    ground_truth_note: str = ""
    n_evaluations: int = 2
    pivots: int = 1
    max_workers: int = 8
    seed: int = 0
    skip: bool = False


@dataclass
class AdapterConfig:
    problem: str = ""
    n: int = 3
    harness: HarnessConfig = field(default_factory=HarnessConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def criteria_arg(self):
        v = self.verifier
        if v.criteria_file:
            return v.criteria_file
        if v.criteria:
            return v.criteria
        return DEFAULT_CRITERIA

    def note(self):
        if self.verifier.ground_truth_note:
            return self.verifier.ground_truth_note
        if self.verifier.criteria_file:
            # Let load_prompts supply the file's Ground Truth Note.
            return None
        return DEFAULT_NOTE

    def validate(self) -> None:
        if not (self.problem or "").strip():
            raise ValueError("config.problem is required")
        n = int(self.n)
        if n < 1:
            raise ValueError("config.n must be >= 1")
        self.n = n
        kind = (self.harness.kind or "subprocess").strip().lower()
        self.harness.kind = kind
        if kind not in ("subprocess", "python", "replay"):
            raise ValueError(f"unknown harness.kind {kind!r}")
        if kind == "subprocess" and not self.harness.command:
            raise ValueError("harness.command is required for kind=subprocess")
        if kind == "python" and not self.harness.callable:
            raise ValueError("harness.callable is required for kind=python")
        if kind == "replay" and not (
                self.harness.traces or self.harness.traces_dir):
            raise ValueError(
                "harness.traces or harness.traces_dir required for kind=replay")
        if self.harness.parallel < 1:
            self.harness.parallel = 1
        if not self.verifier.criteria and not self.verifier.criteria_file:
            self.verifier.criteria = dict(DEFAULT_CRITERIA)


def _merge_dataclass(dc, data: dict, path: str = "") -> None:
    known = {f.name for f in fields(dc)}
    for key, value in data.items():
        if key.startswith("_"):
            continue
        if key not in known:
            loc = f"{path}.{key}" if path else key
            raise ValueError(f"unknown config field {loc}")
        cur = getattr(dc, key)
        if is_dataclass(cur) and isinstance(value, dict):
            _merge_dataclass(cur, value, f"{path}.{key}" if path else key)
        else:
            setattr(dc, key, value)


def config_from_dict(data: dict) -> AdapterConfig:
    if not isinstance(data, dict):
        raise ValueError("config must be a JSON object")
    cfg = AdapterConfig()
    _merge_dataclass(cfg, data)
    cfg.validate()
    return cfg


def load_config(path: str) -> AdapterConfig:
    path = os.path.abspath(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not contain a JSON object")
    cfg = config_from_dict(data)
    base = os.path.dirname(path)

    def rel(p: str) -> str:
        if not p or os.path.isabs(p):
            return p
        return os.path.normpath(os.path.join(base, p))

    cfg.harness.workspace_template = rel(cfg.harness.workspace_template)
    cfg.harness.traces_dir = rel(cfg.harness.traces_dir)
    cfg.harness.traces = [rel(p) for p in (cfg.harness.traces or [])]
    crit = cfg.verifier.criteria_file
    if crit and (os.path.isabs(crit) or crit.endswith(".md")
                 or os.sep in crit or "/" in crit):
        cfg.verifier.criteria_file = rel(crit)
    return cfg


DEMO_PROBLEM = "Demo: make the tests pass and write /tmp/out.txt."


def echo_demo_config(n: int = 3, skip_verify: bool = True) -> AdapterConfig:
    """Built-in fake harness so the UI/CLI work without Qwen/Claude."""
    script = (
        "import os, time\n"
        "idx = int(os.environ.get('HARNESS_INDEX', '0'))\n"
        "problem = os.environ.get('HARNESS_PROBLEM', '')\n"
        "print('=== Agent Step 1 ===')\n"
        "print('Task:', problem[:240])\n"
        "print('[Command] python -m pytest -q')\n"
        "time.sleep(0.15)\n"
        "if idx == 0:\n"
        "    print('[Output] FAILED tests/test_app.py::test_ok')\n"
        "    print('E      AssertionError')\n"
        "else:\n"
        "    print('[Output] 3 passed in 0.04s')\n"
        "print('=== Agent Step 2 ===')\n"
        "print('[Command] cat /tmp/out.txt')\n"
        "print('[Output] done' if idx else '[Output] missing')\n"
    )
    cfg = AdapterConfig(
        problem=DEMO_PROBLEM,
        n=n,
        harness=HarnessConfig(
            kind="subprocess",
            command=["python3", "-c", script],
            timeout_sec=30,
            parallel=n,
            include_stdout=True,
            include_stderr=True,
        ),
        verifier=VerifierConfig(skip=skip_verify, n_evaluations=1, pivots=1),
    )
    cfg.validate()
    return cfg


def echo_python_config(n: int = 3, skip_verify: bool = True) -> AdapterConfig:
    """Same demo traces via the in-package Python hook (no subprocess CLI)."""
    cfg = AdapterConfig(
        problem=DEMO_PROBLEM,
        n=n,
        harness=HarnessConfig(
            kind="python",
            callable="llm_verifier.harness.example_callable:echo_one",
            timeout_sec=30,
            parallel=n,
        ),
        verifier=VerifierConfig(skip=skip_verify, n_evaluations=1, pivots=1),
    )
    cfg.validate()
    return cfg
