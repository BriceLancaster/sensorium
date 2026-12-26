"""GPU witness attach, aggregation, info, and CLI. No GPU and no CUPTI."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sensorium.cli import main
from sensorium.gpu.format import (
    FOOTER_FINAL, NO_STREAM, VERSION, AnchorRecord, FileHeader, FooterRecord,
    KernelRecord, MemcpyRecord, MemsetRecord, SyncRecord, pack_anchor,
    pack_footer, pack_kernel, pack_memcpy, pack_memset, pack_name, pack_sync,
    write_records,
)
from sensorium.query.gpu_events import gpu_event_lines
from sensorium.record import boot
from sensorium.record.gpu_witness import attach_files, stamp
from sensorium.record.gpu_witness_parse import parse_run
from sensorium.store.reader import Trace
from tests.helpers import finalize_synthetic, record_script, run_cli
from tests.programs import synthetic

PROG = "print('hi')\n"
MANGLED = "_Z7vec_addPKfS0_Pfi"


def _header(pid=100, ppid=1, exe="python"):
    return FileHeader(
        version=VERSION, pid=pid, ppid=ppid, layout_id=2,
        cupti_api_version=26, buffer_bytes=8 * 1024 * 1024,
        kernel_layout=11, memcpy_layout=6, memset_layout=4, sync_layout=0,
        exe=exe,
    )


def _anchor(cupti, mono, span=20):
    return AnchorRecord(
        mono_before_ns=mono, cupti_ns=cupti,
        realtime_ns=cupti, mono_after_ns=mono + span,
    )


def _kernel(start, end, *, stream=7, graph=0, name_index=1, device=0):
    return KernelRecord(
        device=device, stream=stream, correlation=1, graph_id=graph,
        graph_node_id=0, start=start, end=end, name_index=name_index,
        grid=(1, 1, 1), block=(1, 1, 1), registers=8,
        static_shared=0, dynamic_shared=0,
    )


def _write_pid(directory: Path, pid: int, records, *, ppid=1, footer=True,
               dropped=0):
    recs = list(records)
    if footer:
        recs.append(pack_footer(FooterRecord(FOOTER_FINAL, 0, dropped, 1)))
    path = directory / f"gpu.{pid}.bin"
    write_records(path, _header(pid=pid, ppid=ppid), recs)
    (directory / f"gpu.{pid}.maps").write_text(
        f"pid={pid}\nppid={ppid}\nexe=python\n")
    return path


def _base_records():
    return [
        pack_anchor(_anchor(10_000, 50_000)),
        pack_name(1, MANGLED),
        pack_kernel(_kernel(10_000, 11_000)),
        pack_kernel(_kernel(12_000, 12_500, graph=9)),
        pack_memcpy(MemcpyRecord(0, 7, 1, 0, 13_000, 13_400, 4096, 1)),
        pack_memset(MemsetRecord(0, 7, 1, 0, 13_500, 13_600, 256)),
        pack_sync(SyncRecord(3, NO_STREAM, 1, 13_600, 20_000)),
        pack_anchor(_anchor(20_000, 60_000)),
    ]


def test_parse_aggregates_union_gaps_and_excludes_sync(tmp_path):
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    _write_pid(gpu, 100, _base_records())
    parsed = parse_run(gpu, target_pid=100)
    kinds = {row.kind for row in parsed.events}
    assert "kernel" in kinds and "memcpy" in kinds and "sync" in kinds
    kernels = [row for row in parsed.events if row.kind == "kernel"]
    assert sum(row.count for row in kernels) == 2
    assert any(json.loads(row.key)["graph"] is True for row in kernels)
    assert parsed.summary["kernels"] == 2
    assert parsed.summary["graph_kernels"] == 1
    # Sync is a long host wait. It must not inflate GPU active time.
    assert parsed.summary["sync_host_ns"] == 6400
    assert parsed.summary["active_sum_ns"] == (
        1000 + 500 + 400 + 100)
    assert parsed.summary["active_union_ns"] <= parsed.summary["active_sum_ns"]
    # Gap between first kernel end 11000 and second start 12000, converted.
    assert parsed.gaps
    assert parsed.gaps[0].dur_ns > 0
    assert parsed.summary["memcpy_bytes"]["HtoD"] == 4096
    assert parsed.overflow == 0
    assert parsed.summary["complete"] is True
    assert parsed.summary["dropped"] == 0
    names = [json.loads(row.key)["name"] for row in kernels]
    assert any("vec_add" in name for name in names)
    assert all("name_mangled" in json.loads(row.key) for row in kernels)


def test_overlap_across_streams_counts_union_once(tmp_path):
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    records = [
        pack_anchor(_anchor(1000, 5000, span=0)),
        pack_name(1, "k"),
        pack_kernel(_kernel(1000, 2000, stream=1)),
        pack_kernel(_kernel(1500, 2500, stream=2)),
    ]
    _write_pid(gpu, 7, records)
    parsed = parse_run(gpu, target_pid=7)
    assert parsed.summary["active_sum_ns"] == 2000
    assert parsed.summary["active_union_ns"] == 1500
    assert parsed.summary["overlap_factor"] == pytest.approx(2000 / 1500)
    assert parsed.summary["idle_ns"] == 0


def test_overflow_counts_new_keys_and_keeps_overflow_ns(tmp_path):
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    records = [pack_anchor(_anchor(1000, 5000, span=0)), pack_name(1, "k")]
    for i in range(5):
        records.append(pack_name(i + 2, f"k{i}"))
        records.append(pack_kernel(_kernel(1000 + i * 10, 1005 + i * 10,
                                           name_index=i + 2, stream=i)))
    _write_pid(gpu, 3, records)
    parsed = parse_run(gpu, target_pid=3, max_keys=2)
    assert len(parsed.events) <= 2 or parsed.limits["stream_collapsed"]
    assert parsed.overflow >= 1
    assert parsed.limits["overflow_ns"] > 0
    assert parsed.summary["kernels"] == 5
    assert parsed.summary["active_sum_ns"] == 25


def test_missing_footer_is_incomplete_and_dropped_unknown(tmp_path):
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    _write_pid(gpu, 11, [
        pack_anchor(_anchor(1000, 5000, span=0)),
        pack_name(1, "k"),
        pack_kernel(_kernel(1000, 1100)),
    ], footer=False)
    parsed = parse_run(gpu, target_pid=11)
    assert parsed.summary["complete"] is False
    assert parsed.summary["dropped"] is None
    assert parsed.procs[0].dropped is None
    assert not parsed.procs[0].flushed
    assert "dropped count is unknown" in parsed.detail


def test_descendant_and_unattributed_roles(tmp_path):
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    _write_pid(gpu, 100, _base_records(), ppid=1)
    _write_pid(gpu, 101, [
        pack_anchor(_anchor(1000, 5000, span=0)),
        pack_footer(FooterRecord(FOOTER_FINAL, 0, 0, 1)),
    ], ppid=100, footer=False)
    _write_pid(gpu, 999, [
        pack_anchor(_anchor(1000, 5000, span=0)),
        pack_name(1, "other"),
        pack_kernel(_kernel(1000, 1100)),
    ], ppid=2)
    parsed = parse_run(gpu, target_pid=100)
    roles = {row.pid: row.role for row in parsed.procs}
    assert roles[100] == "target"
    assert roles[101] == "descendant"
    assert roles[999] == "unattributed"
    assert 999 not in parsed.summary["pids_included"]
    assert parsed.summary["kernels"] == 2


def _record_plain(tmp_path):
    run_id, trace, result = record_script(tmp_path, PROG)
    assert result.returncode == 0, result.stderr
    return run_id, trace


def test_attach_files_writes_tables_and_keeps_fingerprints(tmp_path):
    run_id, trace_path = _record_plain(tmp_path)
    before = Trace.open(trace_path)
    fingerprints = before.fingerprints()
    events = [(e.id, e.kind, e.file if hasattr(e, "file") else e.kind)
              for e in before.events()]
    event_ids = [(e.id, e.kind, e.ts_ns) for e in before.events()]
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    _write_pid(gpu, 100, _base_records())
    parsed = attach_files(trace_path, gpu, target_pid=100, run_id=run_id)
    after = Trace.open(trace_path)
    assert after.fingerprints() == fingerprints
    assert [(e.id, e.kind, e.ts_ns) for e in after.events()] == event_ids
    assert after.meta["gpu_events_status"] == "recorded"
    assert after.meta["capabilities"]["gpu_witness"] is True
    assert after.gpu_events()
    assert after.gpu_gaps() is not None
    assert after.gpu_procs()
    assert parsed.summary["kernels"] == 2
    text = "\n".join(gpu_event_lines(after))
    assert "gpu events: recorded" in text
    assert "kernel(s)" in text
    assert "0 kernel" not in text or parsed.summary["kernels"] == 0
    assert events  # silence unused if events formatting changes


def test_keep_raw_copies_files_beside_the_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    run_id, trace_path = _record_plain(tmp_path)
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    src = _write_pid(gpu, 100, _base_records())
    attach_files(trace_path, gpu, target_pid=100, keep_raw=True, run_id=run_id)
    kept = tmp_path / "sdir" / "gpu-raw" / run_id / "gpu.100.bin"
    assert kept.is_file()
    assert kept.read_bytes() == src.read_bytes()
    meta = Trace.open(trace_path).meta
    assert meta["gpu_witness_limits"]["raw_kept"] is True


def test_default_run_declares_gpu_witness_false(tmp_path):
    run_id, trace, result = record_script(tmp_path, PROG)
    assert result.returncode == 0, result.stderr
    meta = Trace.open(trace).meta
    assert meta["capabilities"]["gpu_witness"] is False
    assert "gpu_events_status" not in meta
    info = run_cli(["info", run_id], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")
    assert info.returncode == 0, info.stderr
    assert "gpu_witness=no" in info.stdout
    assert "gpu events: not witnessed" in info.stdout
    assert "0 kernel" not in info.stdout
    # GPU lines follow OS lines.
    os_at = info.stdout.find("os events:")
    gpu_at = info.stdout.find("gpu events:")
    assert os_at != -1 and gpu_at > os_at


def test_gpu_witness_without_cupti_does_not_fail_the_run(tmp_path, monkeypatch,
                                                         capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "prog.py").write_text("import sys\nsys.exit(7)\n")
    code = main(["run", "--gpu-witness", "--", "prog.py"])
    captured = capsys.readouterr()
    assert code == 7
    assert "run: " in captured.out
    run_id = next(line.split()[1] for line in captured.out.splitlines()
                  if line.startswith("run: "))
    trace = Trace.open(tmp_path / "sdir" / "traces" / f"{run_id}.db")
    meta = trace.meta
    assert meta["capabilities"]["gpu_witness"] is True
    assert meta["gpu_events_status"] in ("unavailable", "blocked", "recorded")
    if meta["gpu_events_status"] != "recorded":
        assert "not zero kernels" in meta["gpu_events_detail"]
        assert trace.gpu_events() is None
        assert "gpu witness:" in captured.err
        text = "\n".join(gpu_event_lines(trace))
        assert "0 kernel" not in text


def test_help_mentions_gpu_witness():
    result = run_cli(["run", "--help"], cwd=".", sensorium_dir="/tmp")
    assert result.returncode == 0
    assert "--gpu-witness" in result.stdout
    assert "--gpu-witness-keep-raw" in result.stdout
    assert "--gpu-witness-signal" in result.stdout
    assert "not zero kernels" in result.stdout


def _info_trace(tmp_path, monkeypatch, status, **extra):
    w = synthetic(tmp_path, monkeypatch)
    caps = {**boot.CAPABILITIES, "os_witness": False, "gpu_witness": True}
    keys = stamp(status=status,
                 backend="cupti" if status == "recorded" else None,
                 detail=extra.pop("detail", f"{status} detail. not zero kernels"),
                 overflow=extra.pop("overflow", 0),
                 extra=extra or None)
    finalize_synthetic(w, capabilities=caps, **keys)
    w.close()
    from sensorium import paths
    return Trace.open(paths.traces_dir() / "20260101-000000-abcdef.db")


@pytest.mark.parametrize("status", ["pending", "unavailable", "blocked"])
def test_info_non_recorded_status_is_not_a_zero(tmp_path, monkeypatch, status):
    detail = {
        "pending": "attachment did not happen. not zero kernels",
        "unavailable": "CUPTI was not found. not zero kernels",
        "blocked": ("no process in this run loaded the GPU witness; either "
                    "CUDA was never initialized or the library could not be "
                    "loaded. not zero kernels"),
    }[status]
    trace = _info_trace(tmp_path, monkeypatch, status, detail=detail)
    text = "\n".join(gpu_event_lines(trace))
    assert status in text
    assert "not zero kernels" in text
    assert "0 kernel" not in text
    assert trace.gpu_events() is None


def test_info_recorded_zero_is_a_measured_zero(tmp_path, monkeypatch):
    w = synthetic(tmp_path, monkeypatch)
    caps = {**boot.CAPABILITIES, "gpu_witness": True}
    finalize_synthetic(
        w, capabilities=caps, gpu_events_schema=1,
        gpu_events_status="recorded", gpu_events_backend="cupti",
        gpu_events_overflow=0,
        gpu_events_detail="measured zero",
        gpu_summary={"kernels": 0, "graph_kernels": 0, "span_ns": 0,
                     "active_union_ns": 0, "idle_ns": 0, "overlap_factor": 0,
                     "dropped": 0, "complete": True, "memcpy_bytes": {},
                     "memcpy_ns": {}})
    w.close()
    from sensorium import paths
    from sensorium.store import db
    path = paths.traces_dir() / "20260101-000000-abcdef.db"
    conn = db.open_trace(path)
    try:
        db.create_gpu_tables(conn)
        db.write_gpu_events(conn, [])
        db.write_gpu_gaps(conn, [])
        db.write_gpu_procs(conn, [])
        conn.commit()
    finally:
        conn.close()
    text = "\n".join(gpu_event_lines(Trace.open(path)))
    assert "0 aggregate(s), 0 kernel(s), overflow 0" in text


def test_pending_inner_stamp(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.setenv("SENSORIUM_GPU_WITNESS_INNER", "1")
    run_file = tmp_path / "run"
    run_file.write_text("")
    monkeypatch.setenv("SENSORIUM_GPU_WITNESS_RUN_FILE", str(run_file))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "prog.py").write_text(PROG)
    code = main(["run", "--gpu-witness", "--", "prog.py"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    run_id = next(line.split()[1] for line in captured.out.splitlines()
                  if line.startswith("run: "))
    trace = Trace.open(tmp_path / "sdir" / "traces" / f"{run_id}.db")
    assert trace.meta["gpu_events_status"] == "pending"
    assert trace.meta["capabilities"]["gpu_witness"] is True
    text = "\n".join(gpu_event_lines(trace))
    assert "pending" in text
    assert "0 kernel" not in text
    written = run_file.read_text().splitlines()
    assert written[0] == "done" and written[1] == run_id


def test_blocked_when_wrapper_sees_no_files(tmp_path, monkeypatch):
    from sensorium.record import gpu_witness

    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "prog.py").write_text(PROG)
    dummy = tmp_path / "libsensorium_gpu_witness.so"
    dummy.write_bytes(b"not a real injector")

    monkeypatch.setattr(gpu_witness, "probe", lambda: None)
    monkeypatch.setattr(gpu_witness.pkg, "witness_library", lambda: dummy)
    code = main(["run", "--gpu-witness", "--", "prog.py"])
    assert code == 0
    traces = list((tmp_path / "sdir" / "traces").glob("*.db"))
    assert len(traces) == 1
    trace = Trace.open(traces[0])
    assert trace.meta["gpu_events_status"] == "blocked"
    detail = trace.meta["gpu_events_detail"]
    assert "CUDA was never initialized" in detail
    assert "library could not be loaded" in detail
    assert "not zero kernels" in detail
    text = "\n".join(gpu_event_lines(trace))
    assert "blocked" in text
    assert "0 kernel" not in text


def test_combined_wrapper_sets_both_inner_markers(tmp_path, monkeypatch):
    from sensorium.record import gpu_witness, os_witness

    seen = {}

    def fake_gpu_probe():
        return None

    def fake_os_probe(backend):
        return None

    def fake_wrap(child_argv, *, keep_raw=False, signal="SIGUSR1",
                  os_backend=None):
        seen["os_backend"] = os_backend
        seen["argv"] = child_argv
        seen["keep_raw"] = keep_raw
        return 0

    monkeypatch.setattr(gpu_witness, "probe", fake_gpu_probe)
    monkeypatch.setattr(os_witness, "probe", fake_os_probe)
    monkeypatch.setattr(gpu_witness, "wrap_gpu_witness", fake_wrap)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "prog.py").write_text(PROG)
    code = main(["run", "--witness", "--gpu-witness", "--gpu-witness-keep-raw",
                 "--", "prog.py"])
    assert code == 0
    assert seen["os_backend"] == "strace"
    assert "--witness" in seen["argv"]
    assert "--gpu-witness" in seen["argv"]
    assert "--gpu-witness-keep-raw" in seen["argv"]
    assert seen["keep_raw"] is True


def test_fingerprints_match_with_and_without_gpu_flag(tmp_path):
    run_a, trace_a, ra = record_script(tmp_path / "a", PROG)
    run_b, trace_b, rb = record_script(
        tmp_path / "b", PROG, extra=["--gpu-witness"])
    assert ra.returncode == 0 and rb.returncode == 0, (ra.stderr, rb.stderr)
    fa = Trace.open(trace_a).fingerprints()
    fb = Trace.open(trace_b).fingerprints()
    assert fa == fb
    ea = [(e.kind, e.line) for e in Trace.open(trace_a).events()]
    eb = [(e.kind, e.line) for e in Trace.open(trace_b).events()]
    assert ea == eb


def test_mcp_record_schema_lists_gpu_flags():
    from sensorium.mcp import tools
    names = {field.name for field in tools.RECORD.fields}
    assert "gpu_witness" in names
    assert "gpu_witness_keep_raw" in names
    assert "gpu_witness_signal" in names
    argv, _ = tools.command_argv(
        tools.table(allow_run=True)["record"],
        {"command": ["prog.py"], "gpu_witness": True,
         "gpu_witness_keep_raw": True, "gpu_witness_signal": "SIGUSR2"})
    assert "--gpu-witness" in argv
    assert "--gpu-witness-keep-raw" in argv
    assert "--gpu-witness-signal=SIGUSR2" in argv


def test_preexisting_injection_path_is_blocked(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.setenv("CUDA_INJECTION64_PATH", "/opt/other.so")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "prog.py").write_text(PROG)
    code = main(["run", "--gpu-witness", "--", "prog.py"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    run_id = next(line.split()[1] for line in captured.out.splitlines()
                  if line.startswith("run: "))
    meta = Trace.open(tmp_path / "sdir" / "traces" / f"{run_id}.db").meta
    # A host without CUPTI reports unavailable before the injection check
    # only if probe() looks at CUPTI first. Our probe checks the existing
    # path first, so this is blocked even without CUPTI.
    assert meta["gpu_events_status"] == "blocked"
    assert "already configured" in meta["gpu_events_detail"]
