"""`sensorium gpu` -- witness a native CUDA process tree, then read it.

`run` spawns the command after `--` with the CUPTI injector configured,
waits, writes one format-4 `lang="native"` trace with no program events,
and attaches the per-PID GPU files. The exit status is the command's
own, including `128 + n` when a signal ended it.

`show` is the read-only query: summary, processes, aggregates and gaps
of a recorded witness. It never prints zero kernels for an unwitnessed,
unavailable, blocked or pending run.

Missing CUPTI or a compiler does not fail the command: the trace says
`unavailable`, which is not zero kernels. A pre-existing
`CUDA_INJECTION64_PATH` is left untouched and recorded as `blocked`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from sensorium import paths, redact
from sensorium.gpu import pkg
from sensorium.query import gpu_show_cmd
from sensorium.record import gpu_witness
from sensorium.store.writer import TraceWriter

RECORDER_NAME = "sensorium-gpu"
LANG = "native"

CAPABILITIES = {
    "line": False,
    "locals": False,
    "return_value": False,
    "tasks": False,
    "threads": False,
    "children": False,
    "stdin": False,
    "output": False,
    "object_identity": False,
    "refocus": False,
    "err_flow": False,
    "os_witness": False,
    "gpu_witness": True,
}

PENDING_DETAIL = (
    "The GPU witness files are written while this process runs. "
    "Aggregates are attached after it exits. A status that is still "
    "pending means that attachment did not happen. Nothing was "
    "witnessed, and this is not zero kernels.")


def add_parser(sub) -> None:
    p = sub.add_parser(
        "gpu",
        help="witness GPU activity of a native CUDA program",
        description="Record GPU kernels, memory copies and idle gaps for a "
                    "native CUDA binary, or show a recorded GPU witness. "
                    "The command after `--` runs as typed. The command's "
                    "own status is the exit status.")
    commands = p.add_subparsers(dest="gpu_cmd", required=True)
    _add_run_parser(commands)
    gpu_show_cmd.add_nested_parser(commands)


def _add_run_parser(sub) -> None:
    p = sub.add_parser(
        "run",
        help="witness GPU activity of a native CUDA program",
        description="Spawn the command after `--` with the CUPTI injector "
                    "and write one format-4 native trace. If CUPTI or a "
                    "compiler is missing, the command still runs and the "
                    "trace says unavailable. That is not zero kernels. A "
                    "server should be sent SIGUSR1 (or --signal) before it "
                    "is stopped, or the footer is missing and the record "
                    "is incomplete.",
        epilog="exit: the command's own status, or 2 to fix the call")
    p.add_argument(
        "--keep-raw", "--gpu-witness-keep-raw", dest="keep_raw",
        action="store_true",
        help="keep the per-PID GPU record files beside the trace under "
             "gpu-raw/<run_id>/")
    p.add_argument(
        "--signal", default="SIGUSR1",
        help="signal used for a GPU snapshot flush (default: SIGUSR1). "
             "A server should be sent this signal before it is stopped.")
    p.add_argument(
        "command", nargs=argparse.REMAINDER,
        help="-- followed by the native command to run, as typed")
    p.set_defaults(func=run_run)


def run_run(args) -> int:
    return run(args)


def run(args) -> int:
    command = list(getattr(args, "command", None) or [])
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("usage: sensorium gpu run [--keep-raw] [--signal SIGNAL] -- "
              "<command> [args...]", file=sys.stderr)
        return 2
    keep_raw = bool(getattr(args, "keep_raw", False))
    signal = getattr(args, "signal", None) or "SIGUSR1"
    failure = gpu_witness.probe()
    started = time.time()
    env = os.environ.copy()
    inject = failure is None
    library = None
    if inject:
        try:
            library = pkg.witness_library()
        except pkg.GpuWitnessError as exc:
            inject = False
            failure = (exc.status, gpu_witness._not_zero(str(exc)))
            print(gpu_witness.cli_note(exc.status, None, failure[1]),
                  file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="sensorium-gpu-") as td:
        gpu_dir = Path(td) / "gpu"
        if inject:
            gpu_dir.mkdir(mode=0o700)
            env[gpu_witness.DIR_ENV] = str(gpu_dir)
            env[gpu_witness.SIGNAL_ENV] = signal
            env[gpu_witness.INJECTION_ENV] = str(library)
        try:
            proc = subprocess.Popen(command, env=env)
        except OSError as exc:
            print(f"error: cannot start {command[0]}: {exc.strerror}",
                  file=sys.stderr)
            return 2
        target_pid = proc.pid
        returncode = proc.wait()
        ended = time.time()
        exit_status = gpu_witness._exit_code(returncode)
        run_id = paths.new_run_id()
        trace = paths.traces_dir() / f"{run_id}.db"
        if inject:
            gpu_stamp = gpu_witness.stamp(
                status="pending", backend="cupti", detail=PENDING_DETAIL)
        else:
            status, detail = failure
            backend = None if status == "unavailable" else "cupti"
            gpu_stamp = gpu_witness.stamp(
                status=status, backend=backend, detail=detail)
        _write_native_trace(
            trace, run_id=run_id, argv=command, start_ts=started,
            end_ts=ended, exit_status=exit_status, gpu_stamp=gpu_stamp)
        note = None
        if inject:
            run_file = Path(td) / "run"
            fd = os.open(run_file, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
            gpu_witness.write_gpu_run_file(
                str(run_file), run_id, exit_status, target_pid)
            note = gpu_witness.attach(gpu_dir, run_file, keep_raw=keep_raw)
        elif failure is not None:
            status, detail = failure
            backend = None if status == "unavailable" else "cupti"
            note = gpu_witness.cli_note(status, backend, detail)
        print(f"run: {run_id}")
        print(f"trace: {trace}")
        if note:
            print(note, file=sys.stderr)
        return exit_status


def _recorder_id() -> str:
    try:
        version = importlib.metadata.version("sensorium-trace")
    except importlib.metadata.PackageNotFoundError:
        version = "uninstalled"
    return f"{RECORDER_NAME} {version}"


def _write_native_trace(path: Path, *, run_id: str, argv: list[str],
                        start_ts: float, end_ts: float, exit_status: int,
                        gpu_stamp: dict) -> None:
    """One format-4 native trace: required meta, no program events."""
    key = redact.Key.load_or_create(paths.trace_root())
    knobs = redact.Knobs.from_environ(os.environ)
    stored, table = redact.env(
        gpu_witness.strip_stored_env(dict(os.environ)), key, knobs)
    redaction = redact.meta(key, knobs, table, by="recorder")
    writer = TraceWriter(path, durable=False)
    try:
        writer.set_meta("run_id", run_id)
        writer.set_meta("argv", list(argv))
        writer.set_meta("cwd", str(Path.cwd()))
        writer.set_meta("env", stored)
        writer.set_meta("env_hash", hashlib.sha256(
            json.dumps(stored, sort_keys=True).encode()).hexdigest()[:16])
        writer.set_meta("redaction", redaction)
        writer.set_meta("recorder", _recorder_id())
        writer.set_meta("lang", LANG)
        writer.set_meta("capabilities", dict(CAPABILITIES))
        writer.set_meta("main_thread_ident", 1)
        writer.set_meta("fingerprint_basis", "per-thread")
        writer.set_meta("truncated_count", 0)
        writer.set_meta("source_hashes", {})
        writer.set_meta("start_ts", start_ts)
        writer.set_meta("end_ts", end_ts)
        writer.set_meta("exit_status", exit_status)
        writer.set_meta("incomplete", True)
        for meta_key, value in gpu_stamp.items():
            writer.set_meta(meta_key, value)
        writer.set_meta("incomplete", False)
    finally:
        writer.close()
