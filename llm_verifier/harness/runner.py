"""Produce one candidate trajectory from a CLI, a Python callable, or files."""

from __future__ import annotations

import glob as globmod
import importlib
import os
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from typing import Optional

from llm_verifier.harness.config import AdapterConfig, HarnessConfig
from llm_verifier.harness.store import SessionStore


class Stopped(RuntimeError):
    """The session was cancelled while a candidate was running."""


def _expand(value: str, mapping: dict) -> str:
    out = value
    for key, replacement in mapping.items():
        out = out.replace("{" + key + "}", replacement)
    return out


def command_list(command, mapping: dict) -> list:
    if isinstance(command, str):
        import shlex
        parts = shlex.split(command)
    else:
        parts = [str(p) for p in command]
    parts = [_expand(p, mapping) for p in parts]
    if parts and parts[0] in ("python", "python3"):
        import sys
        parts[0] = sys.executable
    return parts


def _copy_template(template: str, dest: str) -> None:
    if not template:
        return
    src = os.path.abspath(template)
    if not os.path.isdir(src):
        raise FileNotFoundError(f"workspace_template not a directory: {src}")
    shutil.copytree(src, dest, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".git", "__pycache__",
                                                  "node_modules", ".venv"))


def _write_extra_files(workdir: str, extra_files: dict, mapping: dict) -> None:
    files = dict(extra_files or {})
    files.setdefault("problem.md", mapping.get("problem", ""))
    for rel, content in files.items():
        rel = rel.lstrip("/").replace("..", "")
        path = os.path.join(workdir, rel)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        text = _expand(str(content), mapping)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


def collect_trace(workdir: str, cfg: HarnessConfig,
                  stdout_text: str, stderr_text: str) -> str:
    parts = []
    for pattern in cfg.trace_globs or []:
        paths = sorted(globmod.glob(os.path.join(workdir, pattern),
                                    recursive=True))
        for path in paths:
            if not os.path.isfile(path):
                continue
            rel = os.path.relpath(path, workdir)
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    body = f.read()
            except OSError:
                continue
            if body.strip():
                parts.append(f"=== file:{rel} ===\n{body.rstrip()}\n")
    if cfg.include_stdout and stdout_text.strip():
        parts.append("=== stdout ===\n" + stdout_text.rstrip() + "\n")
    if cfg.include_stderr and stderr_text.strip():
        parts.append("=== stderr ===\n" + stderr_text.rstrip() + "\n")
    return "\n".join(parts).strip() or "(empty trajectory)"


def _load_callable(spec: str):
    if ":" not in spec:
        raise ValueError(
            "harness.callable must look like package.module:function")
    mod_name, func_name = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    fn = getattr(module, func_name, None)
    if fn is None:
        raise ValueError(f"{spec}: {func_name!r} not found in {mod_name}")
    return fn


def _kill_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass


def run_subprocess_candidate(
        cfg: AdapterConfig, store: SessionStore, index: int,
        stop: threading.Event) -> dict:
    hcfg = cfg.harness
    cand_dir = store.candidate_dir(index)
    workdir = store.workdir(index)
    _copy_template(hcfg.workspace_template, workdir)
    mapping = {
        "problem": cfg.problem,
        "problem_file": os.path.join(workdir, "problem.md"),
        "workdir": workdir,
        "index": str(index),
        "session": store.id,
        "session_dir": store.dir,
    }
    _write_extra_files(workdir, hcfg.extra_files, mapping)
    cmd = command_list(hcfg.command, mapping)
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in (hcfg.env or {}).items()})
    env.update({
        "HARNESS_PROBLEM": cfg.problem,
        "HARNESS_INDEX": str(index),
        "HARNESS_WORKDIR": workdir,
        "HARNESS_SESSION": store.id,
    })
    stdout_path = os.path.join(cand_dir, "stdout.log")
    stderr_path = os.path.join(cand_dir, "stderr.log")
    store.emit("candidate", index=index, status="running", cmd=cmd,
               workdir=workdir)
    t0 = time.time()
    if stop.is_set():
        raise Stopped(f"stopped before candidate {index}")
    popen_kw = dict(
        cwd=workdir, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
    )
    if os.name != "nt":
        popen_kw["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kw)
    chunks_out, chunks_err = [], []

    def pump(src, dest_chunks, path, stream_name):
        with open(path, "w", encoding="utf-8") as sink:
            for line in iter(src.readline, ""):
                sink.write(line)
                sink.flush()
                dest_chunks.append(line)
                store.emit("stream", index=index, stream=stream_name,
                           line=line.rstrip("\n"))
                if stop.is_set():
                    _kill_proc(proc)
                    return

    t_out = threading.Thread(
        target=pump, args=(proc.stdout, chunks_out, stdout_path, "stdout"),
        daemon=True)
    t_err = threading.Thread(
        target=pump, args=(proc.stderr, chunks_err, stderr_path, "stderr"),
        daemon=True)
    t_out.start()
    t_err.start()
    deadline = time.time() + float(hcfg.timeout_sec or 3600)
    exit_code = None
    timed_out = False
    while True:
        if stop.is_set():
            _kill_proc(proc)
            raise Stopped(f"stopped candidate {index}")
        remaining = deadline - time.time()
        if remaining <= 0:
            timed_out = True
            _kill_proc(proc)
            break
        try:
            exit_code = proc.wait(timeout=min(0.5, remaining))
            break
        except subprocess.TimeoutExpired:
            continue
    t_out.join(timeout=2)
    t_err.join(timeout=2)
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    stdout_text = "".join(chunks_out)
    stderr_text = "".join(chunks_err)
    if exit_code is None:
        exit_code = proc.poll()
        if exit_code is None:
            exit_code = -9 if timed_out else -15
    duration = time.time() - t0
    trace = collect_trace(workdir, hcfg, stdout_text, stderr_text)
    trace_path = os.path.join(cand_dir, "trace.txt")
    with open(trace_path, "w", encoding="utf-8") as f:
        f.write(trace)
        if not trace.endswith("\n"):
            f.write("\n")
    meta = {
        "index": index,
        "kind": "subprocess",
        "cmd": cmd,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "duration_sec": round(duration, 3),
        "trace_chars": len(trace),
        "ok": exit_code == 0 and not timed_out,
    }
    store.write_candidate_meta(index, meta)
    store.emit("candidate", status="done", index=index, exit_code=exit_code,
               timed_out=timed_out, duration_sec=meta["duration_sec"],
               trace_chars=meta["trace_chars"], ok=meta["ok"])
    return meta


def run_python_candidate(
        cfg: AdapterConfig, store: SessionStore, index: int,
        stop: threading.Event) -> dict:
    if stop.is_set():
        raise Stopped(f"stopped before candidate {index}")
    workdir = store.workdir(index)
    cand_dir = store.candidate_dir(index)
    _copy_template(cfg.harness.workspace_template, workdir)
    mapping = {
        "problem": cfg.problem,
        "problem_file": os.path.join(workdir, "problem.md"),
        "workdir": workdir,
        "index": str(index),
        "session": store.id,
        "session_dir": store.dir,
    }
    _write_extra_files(workdir, cfg.harness.extra_files, mapping)
    fn = _load_callable(cfg.harness.callable)
    store.emit("candidate", index=index, status="running",
               callable=cfg.harness.callable, workdir=workdir)
    t0 = time.time()
    extra_env = {str(k): str(v) for k, v in (cfg.harness.env or {}).items()}
    timeout = float(cfg.harness.timeout_sec or 3600)

    def _call():
        return fn(
            problem=cfg.problem,
            workdir=workdir,
            index=index,
            session_dir=store.dir,
            env=extra_env,
        )

    timed_out = False
    call_error = None
    result = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_call)
        try:
            result = fut.result(timeout=timeout)
        except FuturesTimeout:
            timed_out = True
            call_error = f"python callable timed out after {timeout}s"
        except Exception as e:
            call_error = f"{type(e).__name__}: {e}"
    if stop.is_set():
        raise Stopped(f"stopped candidate {index}")
    duration = time.time() - t0
    if timed_out or call_error:
        trace = f"(harness error)\n{call_error}\n"
        trace_path = os.path.join(cand_dir, "trace.txt")
        with open(trace_path, "w", encoding="utf-8") as f:
            f.write(trace)
        meta = {
            "index": index,
            "kind": "python",
            "callable": cfg.harness.callable,
            "duration_sec": round(duration, 3),
            "trace_chars": len(trace),
            "ok": False,
            "exit_code": -1,
            "timed_out": timed_out,
            "error": call_error,
        }
        store.write_candidate_meta(index, meta)
        store.emit("candidate", status="done", index=index, ok=False,
                   duration_sec=meta["duration_sec"], error=call_error)
        return meta
    stdout_text = stderr_text = ""
    meta_extra = {}
    if isinstance(result, dict):
        trace = result.get("trace") or ""
        stdout_text = result.get("stdout") or ""
        stderr_text = result.get("stderr") or ""
        meta_extra = {k: v for k, v in result.items()
                      if k not in ("trace", "stdout", "stderr")}
        if not trace:
            trace = collect_trace(workdir, cfg.harness, stdout_text, stderr_text)
    else:
        trace = str(result or "")
        if not trace.strip():
            trace = collect_trace(workdir, cfg.harness, "", "")
    trace_path = os.path.join(cand_dir, "trace.txt")
    with open(trace_path, "w", encoding="utf-8") as f:
        f.write(trace if trace.endswith("\n") else trace + "\n")
    if stdout_text:
        with open(os.path.join(cand_dir, "stdout.log"), "w",
                  encoding="utf-8") as f:
            f.write(stdout_text)
    meta = {
        "index": index,
        "kind": "python",
        "callable": cfg.harness.callable,
        "duration_sec": round(duration, 3),
        "trace_chars": len(trace),
        "ok": True,
        "exit_code": 0,
        **{k: v for k, v in meta_extra.items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))},
    }
    store.write_candidate_meta(index, meta)
    store.emit("candidate", status="done", duration_sec=meta["duration_sec"],
               trace_chars=meta["trace_chars"], ok=meta.get("ok"),
               index=index)
    return meta


def replay_candidates(cfg: AdapterConfig, store: SessionStore) -> list:
    paths = [os.path.abspath(p) for p in (cfg.harness.traces or [])]
    traces_dir = cfg.harness.traces_dir
    if traces_dir:
        traces_dir = os.path.abspath(traces_dir)
        if not os.path.isdir(traces_dir):
            raise FileNotFoundError(f"traces_dir not found: {traces_dir}")
        files = []
        for name in sorted(os.listdir(traces_dir)):
            full = os.path.join(traces_dir, name)
            if os.path.isfile(full) and name.endswith(
                    (".txt", ".md", ".json", ".log")):
                files.append(full)
            elif os.path.isdir(full):
                for cand in ("trace.txt", "transcript.md", "trajectory.json"):
                    inner = os.path.join(full, cand)
                    if os.path.isfile(inner):
                        files.append(inner)
                        break
        paths.extend(files)
    if not paths:
        raise ValueError("replay: no trace files found")
    cfg.n = len(paths)
    metas = []
    for i, src in enumerate(paths):
        cand_dir = store.candidate_dir(i)
        with open(src, encoding="utf-8", errors="replace") as f:
            trace = f.read()
        dest = os.path.join(cand_dir, "trace.txt")
        with open(dest, "w", encoding="utf-8") as f:
            f.write(trace if trace.endswith("\n") else trace + "\n")
        meta = {
            "index": i,
            "kind": "replay",
            "source": src,
            "trace_chars": len(trace),
            "ok": True,
            "exit_code": 0,
            "duration_sec": 0.0,
        }
        store.write_candidate_meta(i, meta)
        store.emit("candidate", status="done", index=i, source=src,
                   trace_chars=len(trace), ok=True)
        metas.append(meta)
    return metas


def run_one_candidate(cfg: AdapterConfig, store: SessionStore, index: int,
                      stop: threading.Event) -> dict:
    kind = cfg.harness.kind
    if kind == "subprocess":
        return run_subprocess_candidate(cfg, store, index, stop)
    if kind == "python":
        return run_python_candidate(cfg, store, index, stop)
    raise ValueError(f"run_one_candidate does not handle kind={kind}")
