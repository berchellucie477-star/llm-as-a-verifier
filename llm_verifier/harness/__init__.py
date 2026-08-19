"""Harness-agnostic Best-of-N adapter.

Run any agent CLI or Python callable N times in isolated workdirs, serialize
the traces, pick a winner with ``llm_verifier.select``, and inspect the
session from a zero-build local UI:

    python -m llm_verifier.harness serve
    python -m llm_verifier.harness run --config examples/harness_echo.json
    python -m llm_verifier.harness demo
"""

from llm_verifier.harness.config import (
    AdapterConfig,
    DEFAULT_CRITERIA,
    echo_demo_config,
    echo_python_config,
)
from llm_verifier.harness.engine import RunManager, run_session
from llm_verifier.harness.store import SessionStore

__all__ = [
    "AdapterConfig",
    "DEFAULT_CRITERIA",
    "RunManager",
    "SessionStore",
    "echo_demo_config",
    "echo_python_config",
    "run_session",
]
