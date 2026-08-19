"""Run N harness attempts, then rank them with llm_verifier.select."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from llm_verifier.harness.config import AdapterConfig
from llm_verifier.harness.runner import Stopped, replay_candidates, run_one_candidate
from llm_verifier.harness.store import SessionStore, utc_now


class RunManager:
    """In-process registry of live sessions (used by the UI server)."""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._lock = threading.Lock()
        self._stops = {}
        self._threads = {}

    def store(self, session_id: str) -> SessionStore:
        return SessionStore(self.root, session_id, create=False)

    def start(self, cfg: AdapterConfig,
              session_id: Optional[str] = None) -> SessionStore:
        store = SessionStore(self.root, session_id)
        stop = threading.Event()
        with self._lock:
            self._stops[store.id] = stop
        thread = threading.Thread(
            target=self._run_safe, args=(cfg, store, stop),
            name=f"harness-{store.id}", daemon=True)
        with self._lock:
            self._threads[store.id] = thread
        thread.start()
        return store

    def stop(self, session_id: str) -> bool:
        with self._lock:
            ev = self._stops.get(session_id)
        if ev is None:
            try:
                store = SessionStore(self.root, session_id, create=False)
            except ValueError:
                return False
            status = store.status()
            if status.get("state") in ("running",):
                store.emit("log", level="warn",
                           msg="no live worker; marked stopped")
                store.write_status(state="stopped", phase="stopped",
                                   error="stopped (no live worker)")
                return True
            return False
        ev.set()
        store = SessionStore(self.root, session_id, create=False)
        store.emit("log", level="warn", msg="stop requested")
        return True

    def _run_safe(self, cfg, store, stop):
        try:
            run_session(cfg, store, stop=stop)
        except Stopped as e:
            store.emit("log", level="warn", msg=str(e))
            store.write_status(state="stopped", phase="stopped",
                               finished_at=utc_now(), error=str(e))
        except Exception as e:
            store.emit("log", level="error", msg=f"{type(e).__name__}: {e}")
            store.write_status(state="error", phase="error",
                               finished_at=utc_now(), error=str(e))
        finally:
            with self._lock:
                self._stops.pop(store.id, None)
                self._threads.pop(store.id, None)


def run_session(cfg: AdapterConfig, store: SessionStore,
                stop: Optional[threading.Event] = None) -> dict:
    """Synchronous session: harness phase then verifier phase."""
    stop = stop or threading.Event()
    t_wall = time.time()
    store.write_config(cfg.to_dict())
    store.write_status(
        state="running", phase="harness", started_at=utc_now(),
        error=None, n=cfg.n, kind=cfg.harness.kind)
    store.emit("log", level="info",
               msg=f"session {store.id} n={cfg.n} kind={cfg.harness.kind}")

    if cfg.harness.kind == "replay":
        metas = replay_candidates(cfg, store)
        store.write_config(cfg.to_dict())
        store.write_status(n=cfg.n)
    else:
        metas = _run_harness_pool(cfg, store, stop)

    traces = []
    for i in range(cfg.n):
        path = os.path.join(store.candidate_dir(i), "trace.txt")
        if os.path.isfile(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                traces.append(f.read())
        else:
            traces.append("(empty trajectory)")

    harness_sec = time.time() - t_wall
    result = {"skipped": True, "reason": "verifier not run yet"}
    verify_sec = 0.0
    usage = {}

    if stop.is_set():
        raise Stopped("stopped after harness")

    if cfg.verifier.skip:
        store.emit("log", level="info", msg="verifier skipped (config.verifier.skip)")
        result = {"skipped": True, "reason": "skip"}
        store.write_status(phase="done", state="done", finished_at=utc_now())
    elif all((t or "").strip() in ("", "(empty trajectory)") for t in traces):
        store.emit("log", level="warn", msg="verifier skipped: all traces empty")
        result = {"skipped": True, "reason": "all traces empty"}
        store.write_status(phase="done", state="done", finished_at=utc_now())
    else:
        store.write_status(phase="verify", state="running")
        model = cfg.verifier.model or os.environ.get("OPENAI_MODEL") or ""
        store.emit("log", level="info",
                   msg=f"verifier select() starting model={model or '(default)'}")
        t_v = time.time()
        result, usage = _verify(cfg, store, traces)
        verify_sec = time.time() - t_v
        store.write_status(phase="done", state="done", finished_at=utc_now())

    stats = {
        "n": cfg.n,
        "harness_ok": sum(1 for m in metas if m.get("ok")),
        "harness_fail": sum(1 for m in metas if not m.get("ok")),
        "trace_chars": [m.get("trace_chars", 0) for m in metas],
        "durations_sec": [m.get("duration_sec", 0) for m in metas],
        "harness_sec": round(harness_sec, 3),
        "verify_sec": round(verify_sec, 3),
        "wall_sec": round(time.time() - t_wall, 3),
        "token_usage": usage,
        "selected": result.get("index"),
        "scores": result.get("scores"),
    }
    store.write_stats(stats)
    store.write_result(result)
    store.emit("done", selected=result.get("index"), skipped=result.get("skipped"),
               wall_sec=stats["wall_sec"])
    return store.snapshot()


def _run_harness_pool(cfg, store, stop) -> list:
    n = cfg.n
    metas = [None] * n
    workers = min(int(cfg.harness.parallel), n)
    errors = []

    def job(i):
        try:
            return i, run_one_candidate(cfg, store, i, stop)
        except Stopped:
            raise
        except Exception as e:
            store.emit("log", level="error",
                       msg=f"candidate {i} failed: {type(e).__name__}: {e}")
            meta = {
                "index": i, "ok": False, "exit_code": -1,
                "error": str(e), "trace_chars": 0, "duration_sec": 0.0,
            }
            store.write_candidate_meta(i, meta)
            path = os.path.join(store.candidate_dir(i), "trace.txt")
            if not os.path.isfile(path):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(f"(harness error)\n{e}\n")
            return i, meta

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, i) for i in range(n)]
        for fut in as_completed(futs):
            if stop.is_set():
                break
            try:
                i, meta = fut.result()
                metas[i] = meta
            except Stopped as e:
                errors.append(e)
            except Exception as e:
                errors.append(e)
    if stop.is_set():
        raise Stopped("stopped during harness")
    return [m or {"index": i, "ok": False} for i, m in enumerate(metas)]


def _verify(cfg, store, traces):
    import llm_verifier
    from llm_verifier.fine_grained_reward import MissingAPIKeyError, USAGE

    model = cfg.verifier.model or os.environ.get("OPENAI_MODEL") or ""
    kwargs = dict(
        problem=cfg.problem,
        candidates=traces,
        criteria=cfg.criteria_arg(),
        ground_truth_note=cfg.note(),
        n_evaluations=cfg.verifier.n_evaluations,
        pivots=cfg.verifier.pivots,
        max_workers=cfg.verifier.max_workers,
        cache=store.path("verify_cache.json"),
        progress=False,
        seed=int(cfg.verifier.seed or 0),
    )
    if model:
        kwargs["model"] = model
    USAGE.reset()
    try:
        picked = llm_verifier.select(**kwargs)
    except MissingAPIKeyError as e:
        store.emit("log", level="error", msg=str(e))
        return {"skipped": True, "reason": str(e)}, {}
    except Exception as e:
        store.emit("log", level="error",
                   msg=f"verifier failed: {type(e).__name__}: {e}")
        return {"skipped": True, "reason": f"{type(e).__name__}: {e}"}, USAGE.snapshot()

    usage = llm_verifier.token_usage()
    result = {
        "skipped": False,
        "index": picked.index,
        "ranking": picked.ranking,
        "scores": picked.scores,
        "n_comparisons": picked.n_comparisons,
        "criteria": picked.criteria,
        "model": model or None,
    }
    try:
        for i in range(len(traces)):
            meta = dict(store.candidate_meta(i))
            meta["score"] = picked.scores[i] if i < len(picked.scores) else None
            meta["selected"] = i == picked.index
            store.write_candidate_meta(i, meta)
        store.emit("verify", index=picked.index, scores=picked.scores,
                   n_comparisons=picked.n_comparisons)
    except OSError as e:
        store.emit("log", level="error",
                   msg=f"failed to persist ranking metadata: {e}")
    return result, usage
