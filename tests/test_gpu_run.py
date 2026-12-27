"""`sensorium gpu run`: native CUDA entry point. No GPU and no CUPTI."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from sensorium.cli import main
from sensorium.mcp import tools
from sensorium.store.reader import Trace
from tests.helpers import run_cli
from tests.test_gpu_witness_attach import _base_records, _write_pid


def _run_id(stdout: str) -> str:
    return next(line.split()[1] for line in stdout.splitlines()
                if line.startswith("run: "))


def _trace(sdir: Path, run_id: str) -> Trace:
    return Trace.open(sdir / "traces" / f"{run_id}.db")


def _force_injector(monkeypatch, tmp_path):
    """Pretend CUPTI and the injector are available, without a GPU."""
    from sensorium.gpu import pkg
    from sensorium.record import gpu_witness

    dummy = tmp_path / "libsensorium_gpu_witness.so"
    dummy.write_bytes(b"not a real injector")
    monkeypatch.setattr(gpu_witness, "probe", lambda: None)
    monkeypatch.setattr(pkg, "witness_library", lambda: dummy)
    return dummy


def _plant_pid_files(monkeypatch):
    """When the child is spawned with a witness dir, write synthetic records."""
    real = subprocess.Popen

    def popen(cmd, *args, env=None, **kwargs):
        proc = real(cmd, *args, env=env, **kwargs)
        directory = (env or {}).get("SENSORIUM_GPU_WITNESS_DIR")
        if directory:
            _write_pid(Path(directory), proc.pid, _base_records())
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)


def test_gpu_run_non_gpu_command_writes_native_trace(tmp_path, monkeypatch,
                                                    capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.chdir(tmp_path)
    code = main(["gpu", "run", "--", "python3", "-c",
                 "import sys; sys.exit(7)"])
    captured = capsys.readouterr()
    assert code == 7
    assert "run: " in captured.out
    run_id = _run_id(captured.out)
    trace = _trace(tmp_path / "sdir", run_id)
    meta = trace.meta
    assert meta["trace_format"] == 4
    assert meta["lang"] == "native"
    assert meta["capabilities"]["gpu_witness"] is True
    assert list(trace.events()) == []
    assert trace.fingerprints() == {}
    assert meta["gpu_events_status"] in ("unavailable", "blocked")
    assert "not zero kernels" in meta["gpu_events_detail"]
    assert "0 kernel" not in meta["gpu_events_detail"]
    info = run_cli(["info", run_id], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")
    assert info.returncode == 0, info.stderr
    assert "lang: native" in info.stdout
    assert "gpu events:" in info.stdout
    assert "0 kernel" not in info.stdout
    assert "python ?" not in info.stdout
    assert "no program events" in info.stdout
    assert "recorded before they existed" not in info.stdout
    assert "all calls framed" not in info.stdout
    grep = run_cli(["grep", run_id, "x"], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")
    assert grep.returncode in (0, 1), grep.stderr
    tree = run_cli(["tree", run_id], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")
    assert tree.returncode in (0, 1), tree.stderr
    exceptions = run_cli(["exceptions", run_id], cwd=tmp_path,
                         sensorium_dir=tmp_path / "sdir")
    assert exceptions.returncode == 3, exceptions.stderr
    assert "native trace" in exceptions.stdout
    runs = run_cli(["runs"], cwd=tmp_path, sensorium_dir=tmp_path / "sdir")
    assert runs.returncode == 0, runs.stderr
    assert run_id in runs.stdout


def test_gpu_run_help_mentions_signal_and_keep_raw():
    result = run_cli(["gpu", "run", "--help"], cwd=".", sensorium_dir="/tmp")
    assert result.returncode == 0, result.stderr
    assert "--keep-raw" in result.stdout
    assert "--signal" in result.stdout
    assert "SIGUSR1" in result.stdout
    assert "not zero kernels" in result.stdout


def test_gpu_run_missing_command_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    code = main(["gpu", "run"])
    captured = capsys.readouterr()
    assert code == 2
    assert "usage: sensorium gpu run" in captured.err


def test_unavailable_still_runs_the_command(tmp_path, monkeypatch, capsys):
    from sensorium.record import gpu_witness

    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        gpu_witness, "probe",
        lambda: ("unavailable",
                 "CUPTI was not found. The run was recorded without GPU "
                 "events. Nothing was witnessed, and this is not zero "
                 "kernels."))
    marker = tmp_path / "ran"
    code = main(["gpu", "run", "--", "python3", "-c",
                 f"open({str(marker)!r}, 'w').write('ok')"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert marker.read_text() == "ok"
    run_id = _run_id(captured.out)
    meta = _trace(tmp_path / "sdir", run_id).meta
    assert meta["gpu_events_status"] == "unavailable"
    assert "not zero kernels" in meta["gpu_events_detail"]
    assert "gpu witness:" in captured.err


def test_preexisting_injection_path_is_blocked_and_left_alone(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.setenv("CUDA_INJECTION64_PATH", "/opt/other.so")
    monkeypatch.chdir(tmp_path)
    seen = tmp_path / "seen"
    code = main(["gpu", "run", "--", "python3", "-c",
                 "import os; open(%r, 'w').write("
                 "os.environ.get('CUDA_INJECTION64_PATH', ''))" % str(seen)])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert seen.read_text() == "/opt/other.so"
    meta = _trace(tmp_path / "sdir", _run_id(captured.out)).meta
    assert meta["gpu_events_status"] == "blocked"
    assert "already configured" in meta["gpu_events_detail"]
    assert "not zero kernels" in meta["gpu_events_detail"]


def test_no_pid_files_is_blocked_naming_cuda_and_load(tmp_path, monkeypatch,
                                                     capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.chdir(tmp_path)
    _force_injector(monkeypatch, tmp_path)
    code = main(["gpu", "run", "--", "python3", "-c", "pass"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    trace = _trace(tmp_path / "sdir", _run_id(captured.out))
    assert trace.meta["gpu_events_status"] == "blocked"
    detail = trace.meta["gpu_events_detail"]
    assert "CUDA was never initialized" in detail
    assert "library could not be loaded" in detail
    assert "not zero kernels" in detail
    assert trace.gpu_events() is None
    info = run_cli(["info", trace.meta["run_id"]], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")
    assert info.returncode == 0, info.stderr
    assert "blocked" in info.stdout
    assert "0 kernel" not in info.stdout


def test_synthetic_pid_files_attach_as_recorded(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.chdir(tmp_path)
    _force_injector(monkeypatch, tmp_path)
    _plant_pid_files(monkeypatch)
    code = main(["gpu", "run", "--", "python3", "-c", "pass"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    run_id = _run_id(captured.out)
    trace = _trace(tmp_path / "sdir", run_id)
    assert trace.meta["lang"] == "native"
    assert trace.meta["gpu_events_status"] == "recorded"
    assert trace.meta["capabilities"]["gpu_witness"] is True
    assert trace.gpu_events()
    assert trace.gpu_gaps() is not None
    assert trace.gpu_procs()
    assert list(trace.events()) == []
    assert trace.fingerprints() == {}
    info = run_cli(["info", run_id], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")
    assert info.returncode == 0, info.stderr
    assert "gpu events: recorded" in info.stdout
    assert "kernel(s)" in info.stdout
    assert "lang: native" in info.stdout


def test_keep_raw_and_gc_cleanup(tmp_path, monkeypatch, capsys):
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
    assert any(kept.glob("gpu.*.bin"))
    meta = _trace(tmp_path / "sdir", run_id).meta
    assert meta["gpu_witness_limits"]["raw_kept"] is True
    # A newer run so gc --keep 1 can delete the first.
    code = main(["gpu", "run", "--", "python3", "-c", "pass"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    gc = run_cli(["gc", "--keep", "1"], cwd=tmp_path,
                 sensorium_dir=tmp_path / "sdir")
    assert gc.returncode == 0, gc.stderr
    assert not kept.exists()
    remaining = list((tmp_path / "sdir" / "traces").glob("*.db"))
    assert len(remaining) == 1


def test_keep_raw_alias_gpu_witness_keep_raw(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.chdir(tmp_path)
    _force_injector(monkeypatch, tmp_path)
    _plant_pid_files(monkeypatch)
    code = main(["gpu", "run", "--gpu-witness-keep-raw", "--",
                 "python3", "-c", "pass"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    run_id = _run_id(captured.out)
    assert (tmp_path / "sdir" / "gpu-raw" / run_id).is_dir()


def test_mcp_record_gpu_only_under_allow_run():
    closed = tools.table(allow_run=False)
    assert "record_gpu" not in closed
    opened = tools.table(allow_run=True)
    assert "record_gpu" in opened
    tool = opened["record_gpu"]
    assert tool.executes
    for field in tool.schema.fields:
        assert field.description, field.name
    argv, extras = tools.command_argv(
        tool, {"command": ["./app", "--flag"], "cwd": "/w",
               "keep_raw": True, "signal": "SIGUSR2"})
    assert argv[:2] == ["gpu", "run"]
    assert "--keep-raw" in argv
    assert "--signal" in argv or "--signal=SIGUSR2" in argv
    assert argv[-3:] == ["--", "./app", "--flag"] or argv[-2:] == [
        "./app", "--flag"]
    assert extras.get("cwd") == "/w"
    names = {field.name for field in tool.schema.fields}
    assert "command" in names
    assert "keep_raw" in names
    assert "signal" in names
