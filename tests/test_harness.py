"""Smoke tests for the harness adapter (no external agent CLI, no API key)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from io import StringIO

from llm_verifier.harness.cli import main
from llm_verifier.harness.config import (
    config_from_dict,
    echo_demo_config,
    echo_python_config,
    load_config,
)
from llm_verifier.harness.engine import run_session
from llm_verifier.harness.runner import command_list
from llm_verifier.harness.server import serve
from llm_verifier.harness.store import SessionStore, valid_session_id


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ConfigTests(unittest.TestCase):
    def test_rejects_unknown_kind(self):
        with self.assertRaises(ValueError):
            config_from_dict({"problem": "x", "harness": {"kind": "nope"}})

    def test_session_id_rules(self):
        self.assertTrue(valid_session_id("20260819-120000-abc"))
        self.assertFalse(valid_session_id("../etc"))
        self.assertFalse(valid_session_id("a/b"))
        self.assertFalse(valid_session_id(""))

    def test_load_config_resolves_relative_traces_dir(self):
        cfg = load_config(os.path.join(REPO, "examples", "harness_replay.json"))
        self.assertEqual(cfg.harness.kind, "replay")
        self.assertTrue(os.path.isdir(cfg.harness.traces_dir))
        self.assertTrue(cfg.harness.traces_dir.endswith("demo_traces"))

    def test_python3_rewritten_to_current_interpreter(self):
        import sys
        parts = command_list(["python3", "-c", "print(1)"], {})
        self.assertEqual(parts[0], sys.executable)

    def test_criteria_file_keeps_prompt_note(self):
        cfg = config_from_dict({
            "problem": "x",
            "harness": {"kind": "replay", "traces": ["/tmp/a.txt"]},
            "verifier": {"criteria_file": "terminal_bench", "skip": True},
        })
        self.assertIsNone(cfg.note())
        self.assertEqual(cfg.criteria_arg(), "terminal_bench")


class SessionTests(unittest.TestCase):
    def test_subprocess_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(tmp)
            snap = run_session(echo_demo_config(n=3), store)
            self.assertEqual(snap["status"]["state"], "done")
            self.assertEqual(snap["stats"]["harness_ok"], 3)
            self.assertEqual(len(snap["candidates"]), 3)
            self.assertTrue(snap["result"]["skipped"])
            traces = []
            for i in range(3):
                path = os.path.join(store.candidate_dir(i, create=False), "trace.txt")
                with open(path, encoding="utf-8") as f:
                    traces.append(f.read())
            self.assertIn("FAILED", traces[0])
            self.assertIn("3 passed", traces[1])

    def test_python_echo_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(tmp)
            snap = run_session(echo_python_config(n=2), store)
            self.assertEqual(snap["status"]["state"], "done")
            self.assertEqual(snap["stats"]["harness_ok"], 1)
            self.assertEqual(snap["stats"]["harness_fail"], 1)
            self.assertFalse(store.candidate_meta(0).get("ok"))
            self.assertTrue(store.candidate_meta(1).get("ok"))

    def test_replay_example_traces(self):
        cfg = load_config(os.path.join(REPO, "examples", "harness_replay.json"))
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(tmp)
            snap = run_session(cfg, store)
            self.assertEqual(snap["status"]["state"], "done")
            self.assertEqual(snap["stats"]["n"], 3)
            self.assertEqual(snap["stats"]["harness_ok"], 3)

    def test_cli_demo_no_serve(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = StringIO()
            with redirect_stdout(buf):
                code = main(["demo", "--no-serve", "--n", "2", "--runs-dir", tmp])
            self.assertEqual(code, 0)
            rows = SessionStore.list_sessions(tmp)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["state"], "done")

    def test_unknown_session_does_not_create_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(tmp, "missing-session-id", create=False)
            self.assertFalse(os.path.isdir(store.dir))


class ServerTests(unittest.TestCase):
    def test_health_demo_and_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(StringIO()):
                httpd = serve(tmp, host="127.0.0.1", port=0)
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            host, port = httpd.server_address[:2]
            base = f"http://{host}:{port}"
            try:
                with urllib.request.urlopen(base + "/api/health") as r:
                    health = json.loads(r.read().decode())
                self.assertTrue(health["ok"])
                with urllib.request.urlopen(base + "/") as r:
                    html = r.read().decode()
                self.assertIn("Harness adapter", html)
                req = urllib.request.Request(
                    base + "/api/demo",
                    data=json.dumps({"n": 2, "skip": True}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    self.assertEqual(r.status, 202)
                    body = json.loads(r.read().decode())
                sid = body["id"]
                snap = None
                for _ in range(80):
                    with urllib.request.urlopen(
                            base + "/api/sessions/" + sid) as r:
                        snap = json.loads(r.read().decode())
                    if (snap.get("status") or {}).get("state") in (
                            "done", "error", "stopped"):
                        break
                    time.sleep(0.05)
                self.assertEqual(snap["status"]["state"], "done")
                self.assertEqual(snap["stats"]["harness_ok"], 2)
                with urllib.request.urlopen(
                        base + f"/api/sessions/{sid}/candidates/0/trace") as r:
                    trace = r.read().decode()
                self.assertIn("pytest", trace)
                try:
                    urllib.request.urlopen(base + "/api/sessions/foo..bar")
                    self.fail("expected HTTP error for invalid id")
                except urllib.error.HTTPError as e:
                    self.assertEqual(e.code, 400)
                try:
                    urllib.request.urlopen(
                        base + "/api/sessions/missing-session-id")
                    self.fail("expected 404")
                except urllib.error.HTTPError as e:
                    self.assertEqual(e.code, 404)
                self.assertFalse(
                    os.path.isdir(os.path.join(tmp, "missing-session-id")))
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
