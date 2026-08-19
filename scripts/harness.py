#!/usr/bin/env python3
"""Convenience launcher: python scripts/harness.py serve|run|demo|list."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from llm_verifier.harness.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
