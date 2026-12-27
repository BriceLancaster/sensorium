"""`sensorium gpu show`: recorded GPU witness query. No GPU and no CUPTI."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from sensorium.cli import main
from sensorium.mcp import schema, tools
from sensorium.store import db
from sensorium.store.reader import GpuEvent, GpuGap, GpuProc, Trace
from tests.helpers import finalize_synthetic, run_cli
from tests.programs import synthetic
from tests.test_gpu_run import _force_injector, _plant_pid_files, _run_id
from tests.test_gpu_witness_format import GPU_DETAIL, _gpu_caps, _gpu_keys

RUN = "20260101-000000-abcdef"
OTHER = 5151


def _kernel_key(name="vec_add(float const*, float const*, int)", stream=7):
    return json.dumps(
        {"device": 0, "graph": False, "name": name,
         "name_mangled": "_Z7vec_addPKfS0_Pfi", "stream": stream},
        sort_keys=True, separators=(",", ":"))


def _memcpy_key():
    return json.dumps(
        {"copy_kind": "HtoD", "device": 0, "graph": False, "stream": 7},
        sort_keys=True, separators=(",", ":"))


def _write_gpu_tables(path: Path, *, events, gaps, procs, extra_meta=None):
    conn = db.open_trace(path)
    try:
        db.create_gpu_tables(conn)
        db.write_gpu_events(conn, events)
        db.write_gpu_gaps(conn, gaps)
        db.write_gpu_procs(conn, procs)
        for key, value in (extra_meta or {}).items():
            db.set_meta(conn, key, value)
        conn.commit()
    finally:
        conn.close()


def _summary(**extra):
    data = {
        "complete": True,
        "span_start_ts_ns": 1000,
        "span_end_ts_ns": 21000,
        "span_ns": 20000,
        "active_union_ns": 8000,
        "active_sum_ns": 12000,
        "idle_ns": 12000,
        "overlap_factor": 1.5,
        "kernels": 5,
        "graph_kernels": 1,
        "memcpy_bytes": {"HtoD": 4096},
        "memcpy_ns": {"HtoD": 400},
        "sync_host_ns": 6400,
        "dropped": 0,
        "pids_included": [4242, OTHER],
    }
    data.update(extra)
    return data


def _events():
    return [
        GpuEvent(
            id=1, pid=4242, kind="kernel", key=_kernel_key(), count=5,
            total_ns=28830, min_ns=5700, max_ns=5900, bytes=None,
            graph_count=0, first_obs_id=1, last_obs_id=5,
            first_ts_ns=1000, last_ts_ns=9000, truncated=False),
        GpuEvent(
            id=2, pid=4242, kind="memcpy", key=_memcpy_key(), count=1,
            total_ns=400, min_ns=400, max_ns=400, bytes=4096,
            graph_count=0, first_obs_id=6, last_obs_id=6,
            first_ts_ns=13000, last_ts_ns=13400, truncated=False),
        GpuEvent(
            id=3, pid=OTHER, kind="kernel",
            key=_kernel_key("other_kernel()", stream=3), count=2,
            total_ns=9000, min_ns=4000, max_ns=5000, bytes=None,
            graph_count=1, first_obs_id=1, last_obs_id=2,
            first_ts_ns=2000, last_ts_ns=8000, truncated=True),
        GpuEvent(
            id=4, pid=4242, kind="sync",
            key=json.dumps({"stream": None, "sync_type": "stream"},
                           sort_keys=True, separators=(",", ":")),
            count=1, total_ns=6400, min_ns=6400, max_ns=6400, bytes=None,
            graph_count=0, first_obs_id=7, last_obs_id=7,
            first_ts_ns=13600, last_ts_ns=20000, truncated=False),
    ]


def _gaps():
    return [
        GpuGap(id=1, pid=4242, device_id=0, start_ts_ns=2000, end_ts_ns=2668,
               dur_ns=668, before_kind="kernel", before_name="head_topk",
               after_kind="kernel", after_name="gdn_commit_finish_kernel"),
        GpuGap(id=2, pid=OTHER, device_id=0, start_ts_ns=3000, end_ts_ns=9000,
               dur_ns=6000, before_kind="memcpy", before_name="HtoD",
               after_kind="kernel", after_name="other_kernel"),
    ]


def _procs():
    return [
        GpuProc(pid=4242, ppid=4200, role="target", exe="engine",
                loaded=True, cuda_initialized=True, flushed=True,
                kernels=5, dropped=0, anchors=3),
        GpuProc(pid=OTHER, ppid=4242, role="descendant", exe="python",
                loaded=True, cuda_initialized=True, flushed=True,
                kernels=2, dropped=None, anchors=1),
        GpuProc(pid=4200, ppid=1, role="descendant", exe="python",
                loaded=True, cuda_initialized=False, flushed=True,
                kernels=0, dropped=None, anchors=1),
    ]


def _python_recorded(tmp_path, monkeypatch, *, kernels=5, overflow=0,
                     raw_kept=False, events=None, gaps=None, procs=None,
                     summary=None):
    w = synthetic(tmp_path, monkeypatch, run_id=RUN)
    limits = {"raw_kept": raw_kept, "overflow_ns": 1500 if overflow else 0,
              "hit": ["max_keys"] if overflow else []}
    finalize_synthetic(
        w, capabilities=_gpu_caps(),
        **_gpu_keys("recorded", gpu_events_overflow=overflow),
        gpu_summary=summary if summary is not None else _summary(
            kernels=kernels),
        gpu_witness_limits=limits,
        gpu_clock={"cupti_clock": "realtime", "trace_clock": "monotonic",
                   "anchors": 3, "max_anchor_span_ns": 20,
                   "max_realtime_delta_ns": 4,
                   "method": "anchor-interpolation"})
    w.close()
    path = tmp_path / "sdir" / "traces" / f"{RUN}.db"
    _write_gpu_tables(
        path,
        events=_events() if events is None else events,
        gaps=_gaps() if gaps is None else gaps,
        procs=_procs() if procs is None else procs)
    if raw_kept:
        raw = tmp_path / "sdir" / "gpu-raw" / RUN
        raw.mkdir(parents=True)
        (raw / "gpu.4242.bin").write_bytes(b"raw")
    return path


def _native_recorded(tmp_path, monkeypatch, **kwargs):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    from sensorium.gpu.cli import _write_native_trace
    from sensorium.record.gpu_witness import stamp

    traces = tmp_path / "sdir" / "traces"
    traces.mkdir(parents=True)
    path = traces / f"{RUN}.db"
    extra = {
        "gpu_summary": kwargs.get("summary") or _summary(),
        "gpu_witness_limits": {
            "raw_kept": kwargs.get("raw_kept", False),
            "overflow_ns": 0, "hit": [],
        },
        "gpu_clock": {"method": "anchor-interpolation",
                      "max_anchor_span_ns": 20},
    }
    _write_native_trace(
        path, run_id=RUN, argv=["./app"], start_ts=0.0, end_ts=1.0,
        exit_status=0,
        gpu_stamp=stamp(status="recorded", backend="cupti",
                        detail=GPU_DETAIL["recorded"], extra=extra))
    _write_gpu_tables(
        path,
        events=kwargs.get("events", _events()),
        gaps=kwargs.get("gaps", _gaps()),
        procs=kwargs.get("procs", _procs()))
    return path


def _show(tmp_path, *extra):
    return run_cli(["gpu", "show", RUN, *extra], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")


def test_gpu_show_python_recorded_prints_summary_procs_aggregates_gaps(
        tmp_path, monkeypatch):
    _python_recorded(tmp_path, monkeypatch)
    result = _show(tmp_path)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "gpu events: recorded" in out
    assert "gpu summary:" in out
    assert "GPU active" in out
    assert "overlap" in out
    assert "graph kernels" in out
    assert "gpu processes:" in out
    assert "pid 4242" in out
    assert "role target" in out
    assert "cuda_initialized 1" in out
    assert "pid 4200" in out
    assert "cuda_initialized 0" in out
    assert "gpu aggregates:" in out
    assert "vec_add" in out
    assert "HtoD" in out
    assert "bytes" in out
    assert "stream 7" in out
    assert "gpu gaps:" in out
    assert "head_topk" in out
    assert "before_kind" not in out
    assert "0 kernel" not in out


def test_gpu_show_native_recorded_same_shape(tmp_path, monkeypatch):
    _native_recorded(tmp_path, monkeypatch)
    result = _show(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "gpu events: recorded" in result.stdout
    assert "vec_add" in result.stdout
    assert "gpu processes:" in result.stdout
    assert "gpu gaps:" in result.stdout
    info = run_cli(["info", RUN], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")
    assert "lang: native" in info.stdout


def test_gpu_show_kind_pid_and_limit(tmp_path, monkeypatch):
    _python_recorded(tmp_path, monkeypatch)
    kernels = _show(tmp_path, "--kind", "kernel")
    assert kernels.returncode == 0, kernels.stderr
    kernel_rows = kernels.stdout.split("gpu aggregates:", 1)[1].split(
        "gpu gaps:", 1)[0]
    assert "vec_add" in kernel_rows
    assert "HtoD" not in kernel_rows
    memcpy = _show(tmp_path, "--kind", "memcpy")
    memcpy_rows = memcpy.stdout.split("gpu aggregates:", 1)[1].split(
        "gpu gaps:", 1)[0]
    assert "HtoD" in memcpy_rows
    assert "vec_add" not in memcpy_rows
    pid = _show(tmp_path, "--pid", str(OTHER))
    assert pid.returncode == 0, pid.stderr
    procs = pid.stdout.split("gpu processes:", 1)[1].split(
        "gpu aggregates:", 1)[0]
    assert f"pid {OTHER}  " in procs
    assert "  pid 4242  " not in procs
    pid_rows = pid.stdout.split("gpu aggregates:", 1)[1].split(
        "gpu gaps:", 1)[0]
    assert "other_kernel" in pid_rows
    assert "vec_add" not in pid_rows
    limited = _show(tmp_path, "--limit", "1")
    assert limited.returncode == 0, limited.stderr
    aggregates = limited.stdout.split("gpu aggregates:", 1)[1]
    aggregates = aggregates.split("gpu gaps:", 1)[0]
    rows = [line for line in aggregates.splitlines()
            if line.startswith("  ") and not line.startswith("  ...")]
    assert len(rows) == 1
    assert "vec_add" in rows[0]
    assert "more" in limited.stdout


def test_gpu_show_overflow_and_truncation(tmp_path, monkeypatch):
    _python_recorded(tmp_path, monkeypatch, overflow=4)
    result = _show(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "overflow 4" in result.stdout
    assert "truncated" in result.stdout
    assert "gpu cap: max_keys" in result.stdout


def test_gpu_show_raw_kept_prints_path(tmp_path, monkeypatch):
    _python_recorded(tmp_path, monkeypatch, raw_kept=True)
    result = _show(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "gpu raw: kept at" in result.stdout
    assert str(tmp_path / "sdir" / "gpu-raw" / RUN) in result.stdout


def test_gpu_show_measured_zero_on_recorded_empty(tmp_path, monkeypatch):
    _python_recorded(
        tmp_path, monkeypatch, kernels=0, events=[], gaps=[],
        procs=[GpuProc(pid=4242, ppid=1, role="target", exe="python",
                       loaded=True, cuda_initialized=True, flushed=True,
                       kernels=0, dropped=0, anchors=2)],
        summary=_summary(kernels=0, graph_kernels=0, memcpy_bytes={},
                         memcpy_ns={}))
    result = _show(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "0 kernel(s)" in result.stdout
    assert "gpu processes:" in result.stdout
    assert "pid 4242" in result.stdout
    assert "kernels 0" in result.stdout
    assert "REFUSED" not in result.stdout


def _assert_refused(result, *needles):
    assert result.returncode == 3, result.stdout + result.stderr
    text = result.stdout + result.stderr
    assert "REFUSED:" in text
    assert "0 kernel" not in text
    for needle in needles:
        assert needle in text


def test_gpu_show_refuses_unwitnessed_false(tmp_path, monkeypatch):
    w = synthetic(tmp_path, monkeypatch, run_id=RUN)
    caps = dict(_gpu_caps())
    caps["gpu_witness"] = False
    finalize_synthetic(w, capabilities=caps)
    w.close()
    _assert_refused(_show(tmp_path), "gpu_witness", "false")


def test_gpu_show_refuses_unwitnessed_absent(tmp_path, monkeypatch):
    w = synthetic(tmp_path, monkeypatch, run_id=RUN)
    finalize_synthetic(w)
    w.close()
    _assert_refused(_show(tmp_path), "gpu_witness")


def test_gpu_show_refuses_unavailable_blocked_pending(tmp_path, monkeypatch):
    for status in ("unavailable", "blocked", "pending"):
        run_id = f"20260101-00000{status[0]}-{status[:6]}"
        w = synthetic(tmp_path, monkeypatch, run_id=run_id)
        finalize_synthetic(
            w, capabilities=_gpu_caps(), **_gpu_keys(status))
        w.close()
        result = run_cli(["gpu", "show", run_id], cwd=tmp_path,
                         sensorium_dir=tmp_path / "sdir")
        _assert_refused(result, status, "not zero kernels")


def test_gpu_show_help_has_every_flag():
    result = run_cli(["gpu", "show", "--help"], cwd=".", sensorium_dir="/tmp")
    assert result.returncode == 0, result.stderr
    for flag in ("--kind", "--pid", "--limit"):
        assert flag in result.stdout
    assert "not zero kernels" in " ".join(result.stdout.split())
    top = run_cli(["gpu_show", "--help"], cwd=".", sensorium_dir="/tmp")
    assert top.returncode == 0, top.stderr
    assert "--kind" in top.stdout


def test_mcp_gpu_show_is_placed_and_boots():
    closed = tools.table(allow_run=False)
    assert "gpu_show" in closed
    tool = closed["gpu_show"]
    assert not tool.executes
    names = {field.name for field in tool.schema.fields}
    assert names >= {"run", "kind", "pid", "limit"}
    for field in tool.schema.fields:
        assert field.description, field.name
    derived = schema.derive(
        __import__("sensorium.query.gpu_show_cmd", fromlist=["add_parser"]))
    assert derived.command == "gpu_show"
    argv, extras = tools.command_argv(
        tool, {"run": "last", "kind": "kernel", "pid": 4242, "limit": 3})
    assert argv[:2] == ["gpu", "show"]
    assert extras == {}
    assert "--kind=kernel" in argv or "--kind" in argv
    assert any(word in ("4242", "--pid=4242") or word.endswith("4242")
               for word in argv)


def test_mcp_gpu_show_on_synthetic_trace(tmp_path, monkeypatch):
    _python_recorded(tmp_path, monkeypatch)
    tool = tools.table(allow_run=False)["gpu_show"]
    argv, extras = tools.command_argv(tool, {"run": RUN, "kind": "kernel"})
    assert extras == {}
    result = run_cli(argv, cwd=tmp_path, sensorium_dir=tmp_path / "sdir")
    assert result.returncode == 0, result.stderr
    assert "vec_add" in result.stdout
    assert "HtoD" not in result.stdout.split("gpu aggregates:", 1)[1].split(
        "gpu gaps:", 1)[0]


def test_gc_removes_gpu_raw_after_python_keep_raw(tmp_path, monkeypatch,
                                                 capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "prog.py").write_text("print('hi')\n")
    _force_injector(monkeypatch, tmp_path)
    real = subprocess.run

    def wrapped(cmd, *args, env=None, **kwargs):
        result = real(cmd, *args, env=env, **kwargs)
        directory = (env or {}).get("SENSORIUM_GPU_WITNESS_DIR")
        run_file = (env or {}).get("SENSORIUM_GPU_WITNESS_RUN_FILE")
        if directory and run_file and Path(run_file).is_file():
            lines = Path(run_file).read_text().splitlines()
            if len(lines) >= 4:
                from tests.test_gpu_witness_attach import (
                    _base_records, _write_pid)
                Path(directory).mkdir(parents=True, exist_ok=True)
                _write_pid(Path(directory), int(lines[3]), _base_records())
        return result

    monkeypatch.setattr(subprocess, "run", wrapped)
    code = main(["run", "--gpu-witness", "--gpu-witness-keep-raw",
                 "--", "prog.py"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    traces = sorted((tmp_path / "sdir" / "traces").glob("*.db"),
                    key=lambda path: path.stat().st_mtime)
    assert traces, captured.out + captured.err
    run_id = traces[0].stem
    kept = tmp_path / "sdir" / "gpu-raw" / run_id
    assert kept.is_dir()
    assert any(kept.glob("gpu.*.bin"))
    meta = Trace.open(tmp_path / "sdir" / "traces" / f"{run_id}.db").meta
    assert meta["gpu_witness_limits"]["raw_kept"] is True
    shown = run_cli(["gpu", "show", run_id], cwd=tmp_path,
                    sensorium_dir=tmp_path / "sdir")
    assert shown.returncode == 0, shown.stderr
    assert "gpu raw: kept at" in shown.stdout
    code = main(["run", "--", "prog.py"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert len(list((tmp_path / "sdir" / "traces").glob("*.db"))) == 2
    gc = run_cli(["gc", "--keep", "1"], cwd=tmp_path,
                 sensorium_dir=tmp_path / "sdir")
    assert gc.returncode == 0, gc.stderr
    assert not kept.exists()


def test_gc_removes_gpu_raw_after_gpu_run_keep_raw(tmp_path, monkeypatch,
                                                  capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.chdir(tmp_path)
    _force_injector(monkeypatch, tmp_path)
    _plant_pid_files(monkeypatch)
    code = main(["gpu", "run", "--keep-raw", "--", "python3", "-c", "pass"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    run_id = _run_id(captured.out)
    kept = tmp_path / "sdir" / "gpu-raw" / run_id
    assert kept.is_dir()
    shown = run_cli(["gpu", "show", run_id], cwd=tmp_path,
                    sensorium_dir=tmp_path / "sdir")
    assert shown.returncode == 0, shown.stderr + shown.stdout
    assert "gpu raw: kept at" in shown.stdout
    code = main(["gpu", "run", "--", "python3", "-c", "pass"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    gc = run_cli(["gc", "--keep", "1"], cwd=tmp_path,
                 sensorium_dir=tmp_path / "sdir")
    assert gc.returncode == 0, gc.stderr
    assert not kept.exists()


def test_gc_size_includes_gpu_raw(tmp_path):
    from sensorium.store.gc import list_traces

    root = tmp_path / "store"
    traces = root / "traces"
    traces.mkdir(parents=True)
    path = traces / "rawrun.db"
    conn = db.create_trace(path)
    conn.commit()
    conn.close()
    raw = root / "gpu-raw" / "rawrun"
    raw.mkdir(parents=True)
    (raw / "gpu.1.bin").write_bytes(b"x" * 5000)
    items = {item.run_id: item for item in list_traces(root)}
    assert items["rawrun"].size >= 5000 + path.stat().st_size
