"""Filesystem session store: config, events, candidate logs, stats, result."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def valid_session_id(session_id: str) -> bool:
    return bool(session_id) and bool(_SESSION_ID_RE.fullmatch(session_id)) and ".." not in session_id


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def write_json(path: str, obj: Any) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path: str, default=None):
    if not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid():x}"


class SessionStore:
    """One directory per run. Thread-safe event append."""

    def __init__(self, root: str, session_id: Optional[str] = None,
                 *, create: bool = True):
        self.root = os.path.abspath(root)
        if create:
            os.makedirs(self.root, exist_ok=True)
        sid = session_id or new_session_id()
        if not valid_session_id(sid):
            raise ValueError(f"invalid session id {sid!r}")
        self.id = sid
        self.dir = os.path.join(self.root, self.id)
        self.candidates_dir = os.path.join(self.dir, "candidates")
        self._lock = threading.Lock()
        if create:
            os.makedirs(self.candidates_dir, exist_ok=True)

    def candidate_dir(self, index: int, create: bool = True) -> str:
        path = os.path.join(self.candidates_dir, str(index))
        if create:
            os.makedirs(path, exist_ok=True)
        return path

    def workdir(self, index: int) -> str:
        path = os.path.join(self.candidate_dir(index), "work")
        os.makedirs(path, exist_ok=True)
        return path

    def path(self, *parts: str) -> str:
        return os.path.join(self.dir, *parts)

    def write_status(self, **fields: Any) -> dict:
        with self._lock:
            status = read_json(self.path("status.json"), {}) or {}
            status.update(fields)
            status.setdefault("id", self.id)
            status["updated_at"] = utc_now()
            write_json(self.path("status.json"), status)
            return dict(status)

    def status(self) -> dict:
        return read_json(self.path("status.json"), {}) or {}

    def write_config(self, cfg_dict: dict) -> None:
        write_json(self.path("config.json"), cfg_dict)

    def write_stats(self, stats: dict) -> None:
        write_json(self.path("stats.json"), stats)

    def write_result(self, result: dict) -> None:
        write_json(self.path("result.json"), result)

    def write_candidate_meta(self, index: int, meta: dict) -> None:
        write_json(os.path.join(self.candidate_dir(index), "meta.json"), meta)

    def candidate_meta(self, index: int) -> dict:
        return read_json(
            os.path.join(self.candidate_dir(index, create=False), "meta.json"),
            {}) or {}

    def list_candidate_indices(self) -> list:
        if not os.path.isdir(self.candidates_dir):
            return []
        out = []
        for name in os.listdir(self.candidates_dir):
            if name.isdigit():
                out.append(int(name))
        return sorted(out)

    def emit(self, event_type: str, **payload: Any) -> dict:
        event = {"ts": utc_now(), "type": event_type}
        event.update(payload)
        line = json.dumps(event, ensure_ascii=False) + "\n"
        with self._lock:
            with open(self.path("events.jsonl"), "a", encoding="utf-8") as f:
                f.write(line)
        return event

    def events(self, after: int = 0, limit: int = 2000) -> dict:
        path = self.path("events.jsonl")
        if not os.path.isfile(path):
            return {"events": [], "next": after, "total": 0}
        events = []
        total = 0
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                total = i + 1
                if i < after:
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    events.append({"ts": "", "type": "log",
                                   "level": "error", "msg": line})
                if len(events) >= limit:
                    break
        return {"events": events, "next": after + len(events), "total": total}

    def snapshot(self) -> dict:
        status = self.status()
        cfg = read_json(self.path("config.json"), {}) or {}
        stats = read_json(self.path("stats.json"), {}) or {}
        result = read_json(self.path("result.json"), {}) or {}
        candidates = []
        for i in self.list_candidate_indices():
            meta = self.candidate_meta(i)
            trace_path = os.path.join(self.candidate_dir(i, create=False), "trace.txt")
            meta = dict(meta)
            meta["index"] = i
            if os.path.isfile(trace_path):
                meta["trace_chars"] = os.path.getsize(trace_path)
            candidates.append(meta)
        problem = cfg.get("problem") or ""
        return {
            "id": self.id,
            "status": status,
            "problem_preview": problem[:240],
            "n": cfg.get("n"),
            "config": cfg,
            "stats": stats,
            "result": result,
            "candidates": candidates,
        }

    @classmethod
    def list_sessions(cls, root: str) -> list:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            return []
        rows = []
        for name in sorted(os.listdir(root), reverse=True):
            if not valid_session_id(name):
                continue
            status_path = os.path.join(root, name, "status.json")
            if not os.path.isfile(status_path):
                continue
            store = cls(root, name, create=False)
            snap = store.snapshot()
            rows.append({
                "id": name,
                "phase": (snap["status"] or {}).get("phase"),
                "state": (snap["status"] or {}).get("state"),
                "problem_preview": snap["problem_preview"],
                "n": snap["n"],
                "started_at": (snap["status"] or {}).get("started_at"),
                "finished_at": (snap["status"] or {}).get("finished_at"),
                "selected": (snap["result"] or {}).get("index"),
                "error": (snap["status"] or {}).get("error"),
            })
        return rows
