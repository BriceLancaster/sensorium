"""Optional GPU-event witness for one `sensorium run`.

Off unless `--gpu-witness` is passed. The CUDA driver loads
`libsensorium_gpu_witness.so` when `CUDA_INJECTION64_PATH` names it and
the process initializes CUDA. Missing CUPTI or a compiler does not fail
the run: the trace says `unavailable`, which is not zero kernels.

If `--witness` and `--gpu-witness` are both passed, one wrapper does both.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from sensorium import paths
from sensorium.gpu import pkg
from sensorium.record.gpu_witness_parse import ParseResult, parse_run
from sensorium.record.os_witness import (_backend_command, write_run_file)
from sensorium.store import db

INNER_ENV = "SENSORIUM_GPU_WITNESS_INNER"
RUN_FILE_ENV = "SENSORIUM_GPU_WITNESS_RUN_FILE"
DIR_ENV = "SENSORIUM_GPU_WITNESS_DIR"
SIGNAL_ENV = "SENSORIUM_GPU_WITNESS_SIGNAL"
KEEP_RAW_ENV = "SENSORIUM_GPU_WITNESS_KEEP_RAW"
INJECTION_ENV = "CUDA_INJECTION64_PATH"

STORED_ENV_DROP = (
    INJECTION_ENV, DIR_ENV, INNER_ENV, RUN_FILE_ENV, SIGNAL_ENV, KEEP_RAW_ENV,
    "SENSORIUM_GPU_WITNESS_BUFFER_BYTES",
    "SENSORIUM_GPU_WITNESS_MAX_FILE_BYTES",
    "SENSORIUM_GPU_WITNESS_API",
)

NO_FILE_DETAIL = (
    "no process in this run loaded the GPU witness; either CUDA was never "
    "initialized or the library could not be loaded"
)


@dataclass
class Plan:
    """What `sensorium run` should do with the GPU witness on this process."""
    wrap: bool
    stamp: dict | None
    note: str | None
    run_file: str | None
    keep_raw: bool
    signal: str


def stamp(*, status: str, backend: str | None, detail: str,
          overflow: int = 0, extra: dict | None = None) -> dict:
    """The meta keys a GPU-witnessed run must carry. `backend` may be null."""
    out = {
        "gpu_events_schema": db.GPU_EVENTS_SCHEMA,
        "gpu_events_status": status,
        "gpu_events_backend": backend,
        "gpu_events_overflow": overflow,
        "gpu_events_detail": detail,
    }
    if extra:
        out.update(extra)
    return out


def cli_note(status: str, backend: str | None, detail: str, *,
             aggregates: int | None = None, kernels: int | None = None,
             overflow: int | None = None) -> str:
    if status == "recorded" and aggregates is not None:
        via = f" with {backend}" if backend else ""
        over = 0 if overflow is None else overflow
        kern = 0 if kernels is None else kernels
        return (f"gpu witness: recorded {aggregates} aggregate(s), "
                f"{kern} kernel(s){via}, overflow {over}.")
    who = f" ({backend})" if backend else ""
    return f"gpu witness: {status}{who}. {detail}"


def _not_zero(reason: str) -> str:
    return (f"{reason} The run was recorded without GPU events. "
            "Nothing was witnessed, and this is not zero kernels.")


def strip_stored_env(env: dict) -> dict:
    """Drop injection variables from the environment the trace stores.

    The live process keeps them: CUDA has to see `CUDA_INJECTION64_PATH`.
    """
    return {name: value for name, value in env.items()
            if name not in STORED_ENV_DROP}


def plan_gpu_witness(*, requested: bool, keep_raw: bool = False,
                     signal: str = "SIGUSR1") -> Plan:
    """Decide wrap vs in-process. Pops the wrapper handshake markers so
    they are not stored; leaves the injection variables in the live env."""
    run_file = os.environ.pop(RUN_FILE_ENV, None)
    inner = os.environ.pop(INNER_ENV, None)
    os.environ.pop(KEEP_RAW_ENV, None)
    if not requested:
        return Plan(False, None, None, run_file, keep_raw, signal)
    if inner:
        detail = (
            "The GPU witness files are written while this process runs. "
            "Aggregates are attached after it exits. A status that is still "
            "pending means that attachment did not happen. Nothing was "
            "witnessed, and this is not zero kernels.")
        return Plan(False, stamp(status="pending", backend="cupti",
                                 detail=detail), None, run_file, keep_raw,
                    signal)
    failure = probe()
    if failure is not None:
        status, detail = failure
        backend = None if status == "unavailable" else "cupti"
        return Plan(False, stamp(status=status, backend=backend, detail=detail),
                    cli_note(status, backend, detail), None, keep_raw, signal)
    return Plan(True, None, None, None, keep_raw, signal)


def probe() -> tuple[str, str] | None:
    """None when the injector can be built. Otherwise `(status, detail)`."""
    existing = os.environ.get(INJECTION_ENV)
    if existing:
        return ("blocked", _not_zero(
            f"Another injection library is already configured "
            f"({INJECTION_ENV}={existing})."))
    info = pkg.probe()
    if info.ok:
        try:
            pkg.witness_library()
        except pkg.GpuWitnessUnavailable as exc:
            return ("unavailable", _not_zero(str(exc)))
        except pkg.GpuWitnessBlocked as exc:
            return ("blocked", _not_zero(str(exc)))
        except pkg.GpuWitnessError as exc:
            return (exc.status, _not_zero(str(exc)))
        return None
    status = info.status or "unavailable"
    detail = info.detail or "GPU witness is unavailable."
    if status == "unavailable" and "not zero kernels" not in detail:
        detail = _not_zero(detail)
    elif status != "unavailable" and "not zero kernels" not in detail:
        detail = _not_zero(detail)
    return (status, detail)


def wrap_gpu_witness(child_argv: list[str], *, keep_raw: bool = False,
                     signal: str = "SIGUSR1",
                     os_backend: str | None = None) -> int:
    """Run the inner CLI with the injector configured, then attach.

    When `os_backend` is set, the same wrapper also starts strace or
    bpftrace. Two nested wrappers would each wait for the run file.
    """
    with tempfile.TemporaryDirectory(prefix="sensorium-gpu-") as td:
        root = Path(td)
        gpu_dir = root / "gpu"
        gpu_dir.mkdir(mode=0o700)
        run_file = root / "run"
        fd = os.open(run_file, os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)
        env = os.environ.copy()
        env[INNER_ENV] = "1"
        env[RUN_FILE_ENV] = str(run_file)
        env[DIR_ENV] = str(gpu_dir)
        env[SIGNAL_ENV] = signal
        if keep_raw:
            env[KEEP_RAW_ENV] = "1"
        try:
            library = pkg.witness_library()
        except pkg.GpuWitnessError as exc:
            # Probe already succeeded; a late failure still must not crash
            # the user's program. Fall through to an unwitnessed inner run.
            print(cli_note(exc.status, None, _not_zero(str(exc))),
                  file=sys.stderr)
            env.pop(DIR_ENV, None)
            env.pop(INJECTION_ENV, None)
            proc = subprocess.run(
                [sys.executable, "-m", "sensorium", *child_argv], env=env)
            return _exit_code(proc.returncode)
        env[INJECTION_ENV] = str(library)
        os_log = None
        if os_backend:
            os_log = root / "witness.log"
            fd = os.open(os_log, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
            env["SENSORIUM_OS_WITNESS_INNER"] = "1"
            env["SENSORIUM_OS_WITNESS_RUN_FILE"] = str(run_file)
            cmd = _backend_command(os_backend, os_log, child_argv)
        else:
            cmd = [sys.executable, "-m", "sensorium", *child_argv]
        proc = subprocess.run(cmd, env=env)
        code = _exit_code(proc.returncode)
        if os_backend and os_log is not None:
            from sensorium.record.os_witness import _attach as os_attach
            print(os_attach(os_backend, os_log, run_file, proc.returncode),
                  file=sys.stderr)
        note = attach(gpu_dir, run_file, keep_raw=keep_raw)
        print(note, file=sys.stderr)
        return code


def write_gpu_run_file(path: str, run_id: str, exit_status: int,
                       pid: int) -> None:
    dest = Path(path)
    dest.write_text(f"done\n{run_id}\n{exit_status}\n{pid}\n")
    os.chmod(dest, 0o600)


def attach(gpu_dir: Path, run_file: Path, *, keep_raw: bool = False) -> str:
    try:
        text = run_file.read_text() if run_file.exists() else ""
    except OSError as exc:
        return cli_note("blocked", "cupti", _not_zero(
            f"The GPU witness could not read its run file ({exc})."))
    lines = text.splitlines()
    if len(lines) < 2 or lines[0] != "done" or not paths.is_valid_run_id(lines[1]):
        return cli_note("blocked", "cupti", _not_zero(
            "No run id was written, so GPU events were not attached."))
    run_id = lines[1]
    target_pid = None
    if len(lines) >= 4:
        try:
            target_pid = int(lines[3])
        except ValueError:
            target_pid = None
    trace = paths.traces_dir() / f"{run_id}.db"
    if not trace.is_file():
        return cli_note("blocked", "cupti", _not_zero(
            f"No trace file was found for run {run_id}."))
    files = list(gpu_dir.glob("gpu.*.bin")) if gpu_dir.is_dir() else []
    if not files:
        detail = _not_zero(NO_FILE_DETAIL + ".")
        return _write_failure(trace, detail)
    raw_kept = False
    if keep_raw:
        try:
            _keep_raw(run_id, gpu_dir)
            raw_kept = True
        except OSError:
            raw_kept = False
    try:
        parsed = parse_run(gpu_dir, target_pid=target_pid, raw_kept=raw_kept)
    except Exception as exc:  # noqa: BLE001 -- attachment must not hide the run
        return cli_note("blocked", "cupti", _not_zero(
            f"GPU records could not be attached ({exc}). "
            "The trace status stays pending."))
    if parsed.all_empty_incomplete:
        detail = _not_zero(
            "Every included process file lacks a footer and holds no records.")
        try:
            _write_procs_only(trace, parsed)
        except Exception:
            pass
        if not keep_raw:
            _remove_raw(gpu_dir)
        return _write_failure(trace, detail, raw_kept=raw_kept)
    if not parsed.included_pids:
        detail = _not_zero(
            "GPU witness files were found, but none belonged to the "
            "recorded process or its descendants.")
        try:
            _write_procs_only(trace, parsed)
        except Exception:
            pass
        if not keep_raw:
            _remove_raw(gpu_dir)
        return _write_failure(trace, detail, raw_kept=raw_kept)
    try:
        if raw_kept:
            parsed.limits["raw_kept"] = True
        _write_recorded(trace, parsed)
    except Exception as exc:  # noqa: BLE001
        return cli_note("blocked", "cupti", _not_zero(
            f"GPU records could not be attached ({exc}). "
            "The trace status stays pending."))
    if not keep_raw:
        _remove_raw(gpu_dir)
    return cli_note("recorded", "cupti", parsed.detail,
                    aggregates=len(parsed.events),
                    kernels=parsed.summary.get("kernels", 0),
                    overflow=parsed.overflow)


def attach_files(trace: Path, gpu_dir: Path, *, target_pid: int | None,
                 keep_raw: bool = False, run_id: str | None = None) -> ParseResult:
    """Attach synthetic or captured files to an existing trace. Tests use this."""
    parsed = parse_run(gpu_dir, target_pid=target_pid, raw_kept=keep_raw)
    if keep_raw and run_id:
        _keep_raw(run_id, gpu_dir)
        parsed.limits["raw_kept"] = True
    _write_recorded(trace, parsed)
    return parsed


def _write_failure(trace: Path, detail: str, *, raw_kept: bool = False) -> str:
    extra = {"gpu_witness_limits": {"raw_kept": True}} if raw_kept else None
    try:
        _replace_meta(trace, stamp(status="blocked", backend="cupti",
                                   detail=detail, overflow=0, extra=extra))
    except Exception as exc:  # noqa: BLE001
        return cli_note("blocked", "cupti", _not_zero(
            f"GPU records could not be attached ({exc})."))
    return cli_note("blocked", "cupti", detail)


def _write_recorded(trace: Path, parsed: ParseResult) -> None:
    extra = {
        "gpu_summary": parsed.summary,
        "gpu_clock": parsed.clock,
        "gpu_witness_limits": parsed.limits,
    }
    meta = stamp(status="recorded", backend="cupti", detail=parsed.detail,
                 overflow=parsed.overflow, extra=extra)
    _replace_meta(trace, meta, parsed=parsed)


def _write_procs_only(trace: Path, parsed: ParseResult) -> None:
    conn = db.open_trace(trace)
    try:
        db.create_gpu_tables(conn)
        db.write_gpu_procs(conn, parsed.procs)
        conn.commit()
    finally:
        conn.close()


def _replace_meta(trace: Path, meta: dict,
                  parsed: ParseResult | None = None) -> None:
    conn = db.open_trace(trace)
    try:
        caps = db.get_meta(conn, "capabilities")
        if isinstance(caps, dict):
            caps = dict(caps)
            caps["gpu_witness"] = True
            db.set_meta(conn, "capabilities", caps)
        for key, value in meta.items():
            db.set_meta(conn, key, value)
        if parsed is not None:
            db.create_gpu_tables(conn)
            db.write_gpu_events(conn, parsed.events)
            db.write_gpu_gaps(conn, parsed.gaps)
            db.write_gpu_procs(conn, parsed.procs)
        conn.commit()
    finally:
        conn.close()


def _keep_raw(run_id: str, gpu_dir: Path) -> None:
    dest = paths.trace_root() / "gpu-raw" / run_id
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    for path in gpu_dir.glob("gpu.*"):
        target = dest / path.name
        shutil.copy2(path, target)
        os.chmod(target, 0o600)


def _remove_raw(gpu_dir: Path) -> None:
    if not gpu_dir.is_dir():
        return
    for path in gpu_dir.glob("gpu.*"):
        try:
            path.unlink()
        except OSError:
            pass


def write_gpu_witness_meta(w, gpu_witness) -> None:
    """Write the GPU witness keys during finalize. `None` writes nothing."""
    if not gpu_witness:
        return
    for meta_key in ("gpu_events_schema", "gpu_events_status",
                     "gpu_events_backend", "gpu_events_overflow",
                     "gpu_events_detail"):
        w.set_meta_final(meta_key, gpu_witness[meta_key])
    for extra in ("gpu_witness_limits", "gpu_summary", "gpu_clock"):
        if extra in gpu_witness:
            w.set_meta_final(extra, gpu_witness[extra])


def _exit_code(code: int) -> int:
    if code < 0:
        code = 128 + (-code)
    if code > 255:
        code = 1
    return code


# Re-export so CLI can keep writing the OS run file shape when only the
# OS wrapper is used. GPU wrap writes the pid as a fourth line.
__all__ = [
    "Plan", "attach", "attach_files", "cli_note", "plan_gpu_witness",
    "probe", "stamp", "strip_stored_env", "wrap_gpu_witness",
    "write_gpu_run_file", "write_gpu_witness_meta", "write_run_file",
]
