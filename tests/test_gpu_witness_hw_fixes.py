"""Hardware-verification fixes for the GPU witness. No GPU required.

CUDA 13.1 compile selection, readable kernel names under the key-byte
cap, wrapper-process completeness, and keep-raw / display nits.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from sensorium.cli import main
from sensorium.gpu import pkg
from sensorium.gpu.format import (
    FOOTER_FINAL, FileHeader, FooterRecord, KernelRecord, MemcpyRecord,
    MemsetRecord, VERSION, pack_anchor, pack_footer, pack_kernel,
    pack_memcpy, pack_memset, pack_name, write_records,
)
from sensorium.query.gpu_events import gpu_event_lines
from sensorium.record.gpu_witness import attach
from sensorium.record.gpu_witness_keys import (
    MAX_KEY_BYTES, _template_head, clip_key,
)
from sensorium.record.gpu_witness_parse import parse_run
from sensorium.store.reader import Trace
from tests.helpers import record_script, run_cli
from tests.test_gpu_run import _force_injector, _run_id
from tests.test_gpu_show import RUN, _python_recorded
from tests.test_gpu_witness_attach import _anchor, _kernel, _write_pid
from tests.test_gpu_witness_format import _gpu_caps, _gpu_keys

ROOT = Path(__file__).resolve().parents[1]
CUDA131 = Path(__file__).resolve().parent / "fixtures" / "cupti_cuda131"
PROG = "print('hi')\n"

BASALT_NAME = (
    "void basalt::kernels::xt::gate_up_tma<2048>"
    "(float const*, float const*, float*, int)"
)
BASALT_MANGLED = (
    "_ZN6basalt7kernels2xt12gate_up_tmaILi2048EEE"
    "vPKfS2_Pfiii_basalt_gate_up_tma_2048_padding_XXXXXXXXXXXXXXXX"
)
PYTORCH_NAME = (
    "void at::native::vectorized_elementwise_kernel<4, "
    "at::native::CUDAFunctor_add<float>, std::array<char, 4ul> >"
    "(at::TensorIteratorBase&, at::native::CUDAFunctor_add<float> const&)"
)
PYTORCH_MANGLED = (
    "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_16CUDAFunctor_addIfEE"
    "St5arrayIcLm4EEEEvRNS0_20TensorIteratorBaseERKNS0_16CUDAFunctor_addIfEE"
    "_pytorch_add_float_padding_YYYYYYYYYYYYYYYYYYYYYYYY"
)
PYTORCH_MUL_NAME = (
    "void at::native::vectorized_elementwise_kernel<4, "
    "at::native::CUDAFunctor_mul<float>, std::array<char, 4ul> >"
    "(at::TensorIteratorBase&, at::native::CUDAFunctor_mul<float> const&)"
)
PYTORCH_MUL_MANGLED = (
    "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_16CUDAFunctor_mulIfEE"
    "St5arrayIcLm4EEEEvRNS0_20TensorIteratorBaseERKNS0_16CUDAFunctor_mulIfEE"
    "_pytorch_mul_float_padding_ZZZZZZZZZZZZZZZZZZZZZZZZ"
)
BASALT_ANON_Q8_NAME = (
    "void basalt::kernels::(anonymous namespace)::native_q8p_chain_kernel<"
    "128, 64, 32, float, true, basalt::kernels::QuantLayout::Q8Packed, 16>"
    "(float const*, signed char const*, float*, int, int, int, float)"
)
BASALT_ANON_Q8_MANGLED = (
    "_ZN6basalt7kernels12_GLOBAL__N_123native_q8p_chain_kernel"
    "ILi128ELi64ELi32EfLb1ENS0_11QuantLayoutELi16EEEvPKfPKaPfiiif"
    "_basalt_anon_q8_padding_XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
)
BASALT_ANON_GROUPED_NAME = (
    "void basalt::kernels::(anonymous namespace)::grouped_up_kernel<"
    "256, 128, 64, __half, false, basalt::kernels::QuantLayout::Q4Grouped, 8>"
    "(__half const*, signed char const*, __half*, int, int, int)"
)
BASALT_ANON_GROUPED_MANGLED = (
    "_ZN6basalt7kernels12_GLOBAL__N_117grouped_up_kernel"
    "ILi256ELi128ELi64E6__halfLb0ENS0_11QuantLayoutELi8EEEvPKS2_PKaPS2_iii"
    "_basalt_anon_grouped_padding_YYYYYYYYYYYYYYYYYYYYYYYYYYYY"
)
PYTORCH_CAT_FLOAT_NAME = (
    "void at::native::(anonymous namespace)::CatArrayBatchedCopy<"
    "float, unsigned int, 4, 1, at::native::CatArrInputTensorMetadata>"
    "(float* const*, float const* const*, "
    "at::native::CatArrInputTensorMetadata const*, unsigned int, "
    "unsigned int, unsigned int)"
)
PYTORCH_CAT_FLOAT_MANGLED = (
    "_ZN2at6native12_GLOBAL__N_119CatArrayBatchedCopyIfjLi4ELi1ENS0_"
    "26CatArrInputTensorMetadataEEEvPT_PKS4_PKT0_jjj"
    "_pytorch_cat_float_padding_AAAAAAAAAAAAAAAAAAAAAAAAAAAA"
)
PYTORCH_CAT_HALF_NAME = (
    "void at::native::(anonymous namespace)::CatArrayBatchedCopy<"
    "c10::Half, unsigned int, 4, 1, at::native::CatArrInputTensorMetadata>"
    "(c10::Half* const*, c10::Half const* const*, "
    "at::native::CatArrInputTensorMetadata const*, unsigned int, "
    "unsigned int, unsigned int)"
)
PYTORCH_CAT_HALF_MANGLED = (
    "_ZN2at6native12_GLOBAL__N_119CatArrayBatchedCopyIN3c104HalfEjLi4ELi1E"
    "NS0_26CatArrInputTensorMetadataEEEvPT_PKS6_PKT0_jjj"
    "_pytorch_cat_half_padding_BBBBBBBBBBBBBBBBBBBBBBBBBBBB"
)


def _header(pid=100, ppid=1, exe="python"):
    return FileHeader(
        version=VERSION, pid=pid, ppid=ppid, layout_id=2,
        cupti_api_version=26, buffer_bytes=8 * 1024 * 1024,
        kernel_layout=11, memcpy_layout=6, memset_layout=4, sync_layout=2,
        exe=exe,
    )


def _write_raw(directory: Path, pid: int, records, *, ppid=1, footer=True,
               dropped=0, exe="python"):
    recs = list(records)
    if footer:
        recs.append(pack_footer(FooterRecord(FOOTER_FINAL, 0, dropped, 1)))
    path = directory / f"gpu.{pid}.bin"
    write_records(path, _header(pid=pid, ppid=ppid, exe=exe), recs)
    (directory / f"gpu.{pid}.maps").write_text(
        f"pid={pid}\nppid={ppid}\nexe={exe}\n")
    return path


def _cuda131_install(root: Path) -> Path:
    include = root / "targets" / "x86_64-linux" / "include"
    lib = root / "targets" / "x86_64-linux" / "lib"
    include.mkdir(parents=True)
    lib.mkdir(parents=True)
    (include / "cupti.h").write_text((CUDA131 / "cupti.h").read_text())
    (include / "cupti_version.h").write_text("#define CUPTI_API_VERSION 26\n")
    stub_o = root / "cupti_stub.o"
    subprocess.run(
        ["gcc", "-fPIC", "-O2", "-Wall", "-Wextra", "-I", str(CUDA131),
         "-c", str(CUDA131 / "cupti_stub.c"), "-o", str(stub_o)],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        ["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra",
         "-I", str(CUDA131), str(CUDA131 / "cupti_stub.c"),
         "-o", str(lib / "libcupti.so")],
        check=True, capture_output=True, text=True,
    )
    return root


def test_cuda131_header_probe_matches_numbered_layouts(tmp_path):
    root = _cuda131_install(tmp_path / "cuda-13.1")
    got = pkg.find_cuda([root])
    assert got.kernel_layout == 11
    assert got.memcpy_layout == 6
    assert got.memset_layout == 4
    assert got.sync_layout == 2
    assert got.layout_id == 2


def test_injector_compiles_against_cuda131_legacy_aliases(tmp_path):
    """Unversioned CUDA 13.1 aliases lack graphId; numbered structs have it."""
    src = ROOT / "c" / "gpu_witness" / "sensorium_gpu_witness.c"
    root = _cuda131_install(tmp_path / "cuda-13.1")
    cuda = pkg.find_cuda([root])
    out = tmp_path / "libsensorium_gpu_witness.so"
    cmd = [
        "gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra",
        f"-DSENSORIUM_LAYOUT_ID={cuda.layout_id}",
        f"-DSENSORIUM_KERNEL_LAYOUT={cuda.kernel_layout}",
        f"-DSENSORIUM_MEMCPY_LAYOUT={cuda.memcpy_layout}",
        f"-DSENSORIUM_MEMSET_LAYOUT={cuda.memset_layout}",
        f"-DSENSORIUM_SYNC_LAYOUT={cuda.sync_layout}",
        "-I", str(cuda.cupti_h.parent), str(src),
        "-o", str(out), "-L", str(cuda.lib_dir),
        "-lcupti", "-ldl", "-lpthread",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.strip() == "", proc.stderr
    assert out.is_file()


def test_pkg_compile_builds_against_probed_cuda131_layouts(tmp_path, monkeypatch):
    root = _cuda131_install(tmp_path / "cuda-13.1")
    cuda = pkg.find_cuda([root])
    src = ROOT / "c" / "gpu_witness" / "sensorium_gpu_witness.c"
    dest = tmp_path / "libsensorium_gpu_witness.so"
    pkg._compile(src, dest, "gcc", cuda)
    assert dest.is_file()


def _kernel_key(name, mangled):
    return {
        "name": name,
        "name_mangled": mangled,
        "device": 0,
        "stream": 7,
        "graph": False,
    }


def test_clip_key_keeps_basalt_and_pytorch_names_readable():
    basalt, bcut = clip_key(_kernel_key(BASALT_NAME, BASALT_MANGLED))
    pytorch, pcut = clip_key(_kernel_key(PYTORCH_NAME, PYTORCH_MANGLED))
    mul, mcut = clip_key(_kernel_key(PYTORCH_MUL_NAME, PYTORCH_MUL_MANGLED))
    assert len(basalt.encode("utf-8")) <= MAX_KEY_BYTES
    assert len(pytorch.encode("utf-8")) <= MAX_KEY_BYTES
    assert len(mul.encode("utf-8")) <= MAX_KEY_BYTES
    bname = json.loads(basalt)["name"]
    pname = json.loads(pytorch)["name"]
    mname = json.loads(mul)["name"]
    assert "gate_up_tma<2048>" in bname
    assert "basalt::kernels::xt" in bname
    assert "vectorized_elementwise_kernel" in pname
    assert "CUDAFunctor_add<float>" in pname
    assert "CUDAFunctor_mul<float>" in mname
    assert pname != mname
    assert bname != "void bas..."
    assert not pname.startswith("void at:...")
    assert "name_mangled" in json.loads(basalt)
    assert "name_mangled" in json.loads(pytorch)
    # The cap may still clip mangled or parameters; the names stay distinct.
    assert isinstance(bcut, bool) and isinstance(pcut, bool) and isinstance(mcut, bool)


def test_parse_keeps_long_kernel_names_distinct(tmp_path, monkeypatch):
    gpu = tmp_path / "gpu"
    gpu.mkdir()

    def fake_demangle(mangled):
        from sensorium.gpu.demangle import DemangleResult
        table = {
            BASALT_MANGLED: BASALT_NAME,
            PYTORCH_MANGLED: PYTORCH_NAME,
            PYTORCH_MUL_MANGLED: PYTORCH_MUL_NAME,
        }
        name = table.get(mangled, mangled)
        return DemangleResult(name=name, name_mangled=mangled, demangler="none")

    monkeypatch.setattr(
        "sensorium.record.gpu_witness_parse.demangle", fake_demangle)
    records = [pack_anchor(_anchor(1000, 5000, span=0))]
    for index, mangled in enumerate(
            (BASALT_MANGLED, PYTORCH_MANGLED, PYTORCH_MUL_MANGLED), start=1):
        records.append(pack_name(index, mangled))
        records.append(pack_kernel(_kernel(
            1000 + index * 100, 1050 + index * 100, name_index=index)))
    _write_pid(gpu, 42, records)
    parsed = parse_run(gpu, target_pid=42)
    names = [json.loads(row.key)["name"] for row in parsed.events
             if row.kind == "kernel"]
    assert len(names) == 3
    assert len(set(names)) == 3
    joined = " ".join(names)
    assert "gate_up_tma<2048>" in joined
    assert "CUDAFunctor_add<float>" in joined
    assert "CUDAFunctor_mul<float>" in joined
    assert "void bas..." not in joined
    assert "void at:..." not in joined


def _clipped_name(name, mangled):
    key, _cut = clip_key(_kernel_key(name, mangled))
    assert len(key.encode("utf-8")) <= MAX_KEY_BYTES
    return json.loads(key)["name"]


def test_clip_key_keeps_anonymous_namespace_basalt_kernels_distinct():
    q8 = _clipped_name(BASALT_ANON_Q8_NAME, BASALT_ANON_Q8_MANGLED)
    grouped = _clipped_name(BASALT_ANON_GROUPED_NAME, BASALT_ANON_GROUPED_MANGLED)
    assert q8 != grouped
    assert q8 != "basalt::kernels::"
    assert grouped != "basalt::kernels::"
    assert "native_q8p_chain_kernel" in q8
    assert "grouped_up_kernel" in grouped
    assert "(anonymous namespace)" in q8
    assert "(anonymous namespace)" in grouped


def test_clip_key_keeps_anonymous_namespace_pytorch_cat_kernels_distinct():
    flt = _clipped_name(PYTORCH_CAT_FLOAT_NAME, PYTORCH_CAT_FLOAT_MANGLED)
    half = _clipped_name(PYTORCH_CAT_HALF_NAME, PYTORCH_CAT_HALF_MANGLED)
    assert flt != half
    assert flt != "at::native::"
    assert half != "at::native::"
    assert "CatArrayBatchedCopy" in flt
    assert "CatArrayBatchedCopy" in half
    assert "float" in flt
    assert "c10::Half" in half


def test_template_head_keeps_anonymous_namespace_without_parameter_list():
    bare = "basalt::kernels::(anonymous namespace)::native_q8p_chain_kernel"
    assert _template_head(bare) == bare
    trailing_ns = "basalt::kernels::(anonymous namespace)"
    assert _template_head(trailing_ns) == trailing_ns


def test_template_head_strips_nested_parameter_list_parens():
    name = (
        "basalt::kernels::(anonymous namespace)::launch_with_cb"
        "(int, void (*)(int, float), char)"
    )
    assert _template_head(name) == (
        "basalt::kernels::(anonymous namespace)::launch_with_cb"
    )


def test_template_head_ignores_parens_inside_template_arguments():
    name = (
        "at::native::(anonymous namespace)::CatArrayBatchedCopy<"
        "Foo<(sizeof(int) > 2)>, 4>(float* const*, int)"
    )
    assert _template_head(name) == (
        "at::native::(anonymous namespace)::CatArrayBatchedCopy<"
        "Foo<(sizeof(int) > 2)>, 4>"
    )


def test_clip_key_anonymous_namespace_long_name_keeps_kernel_under_cap():
    long_args = ", ".join(
        f"basalt::kernels::VeryLongTemplateArgTypeName{i}" for i in range(10)
    )
    q8_name = (
        "void basalt::kernels::(anonymous namespace)::native_q8p_chain_kernel<"
        f"{long_args}>(float const*, float*, int)"
    )
    grouped_name = (
        "void basalt::kernels::(anonymous namespace)::grouped_up_kernel<"
        f"{long_args}>(__half const*, __half*, int)"
    )
    q8 = _clipped_name(q8_name, BASALT_ANON_Q8_MANGLED + "Q" * 80)
    grouped = _clipped_name(grouped_name, BASALT_ANON_GROUPED_MANGLED + "G" * 80)
    assert q8 != grouped
    assert "native_q8p_chain_kernel" in q8
    assert "grouped_up_kernel" in grouped
    assert q8 != "basalt::kernels::"
    assert grouped != "basalt::kernels::"


def test_parse_keeps_anonymous_namespace_kernel_names_distinct(
        tmp_path, monkeypatch):
    gpu = tmp_path / "gpu"
    gpu.mkdir()

    def fake_demangle(mangled):
        from sensorium.gpu.demangle import DemangleResult
        table = {
            BASALT_ANON_Q8_MANGLED: BASALT_ANON_Q8_NAME,
            BASALT_ANON_GROUPED_MANGLED: BASALT_ANON_GROUPED_NAME,
            PYTORCH_CAT_FLOAT_MANGLED: PYTORCH_CAT_FLOAT_NAME,
            PYTORCH_CAT_HALF_MANGLED: PYTORCH_CAT_HALF_NAME,
        }
        name = table.get(mangled, mangled)
        return DemangleResult(name=name, name_mangled=mangled, demangler="none")

    monkeypatch.setattr(
        "sensorium.record.gpu_witness_parse.demangle", fake_demangle)
    records = [pack_anchor(_anchor(1000, 5000, span=0))]
    mangled_names = (
        BASALT_ANON_Q8_MANGLED, BASALT_ANON_GROUPED_MANGLED,
        PYTORCH_CAT_FLOAT_MANGLED, PYTORCH_CAT_HALF_MANGLED,
    )
    for index, mangled in enumerate(mangled_names, start=1):
        records.append(pack_name(index, mangled))
        records.append(pack_kernel(_kernel(
            1000 + index * 100, 1050 + index * 100, name_index=index)))
    _write_pid(gpu, 42, records)
    parsed = parse_run(gpu, target_pid=42)
    names = [json.loads(row.key)["name"] for row in parsed.events
             if row.kind == "kernel"]
    assert len(names) == 4
    assert len(set(names)) == 4
    joined = " ".join(names)
    assert "native_q8p_chain_kernel" in joined
    assert "grouped_up_kernel" in joined
    assert "CatArrayBatchedCopy" in joined
    assert "basalt::kernels::" not in names
    assert "at::native::" not in names


def test_wrapper_without_cuda_does_not_spoil_complete_engine(tmp_path):
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    _write_raw(gpu, 100, [pack_anchor(_anchor(1000, 5000, span=0))],
               ppid=1, footer=False, exe="python")
    _write_raw(gpu, 101, [
        pack_anchor(_anchor(1000, 5000, span=0)),
        pack_name(1, "k"),
        pack_kernel(_kernel(1000, 1100)),
        pack_memcpy(MemcpyRecord(0, 7, 1, 0, 1200, 1300, 64, 1)),
    ], ppid=100, footer=True, dropped=0, exe="basalt")
    parsed = parse_run(gpu, target_pid=100)
    roles = {row.pid: row for row in parsed.procs}
    assert roles[100].cuda_initialized == 0
    assert roles[100].kernels == 0
    assert roles[100].flushed == 0
    assert roles[101].cuda_initialized == 1
    assert roles[101].flushed == 1
    assert parsed.summary["complete"] is True
    assert parsed.summary["dropped"] == 0
    assert parsed.summary["kernels"] == 1


def test_unflushed_cuda_process_stays_incomplete(tmp_path):
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    _write_raw(gpu, 100, [pack_anchor(_anchor(1000, 5000, span=0))],
               ppid=1, footer=False, exe="python")
    _write_raw(gpu, 101, [
        pack_anchor(_anchor(1000, 5000, span=0)),
        pack_name(1, "k"),
        pack_kernel(_kernel(1000, 1100)),
    ], ppid=100, footer=False, exe="basalt")
    parsed = parse_run(gpu, target_pid=100)
    assert parsed.summary["complete"] is False
    assert parsed.summary["dropped"] is None


def test_lone_sigkilled_process_stays_incomplete(tmp_path):
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    _write_raw(gpu, 7, [
        pack_anchor(_anchor(1000, 5000, span=0)),
        pack_name(1, "k"),
        pack_kernel(_kernel(1000, 1100)),
    ], footer=False)
    parsed = parse_run(gpu, target_pid=7)
    assert parsed.summary["complete"] is False
    assert parsed.summary["dropped"] is None


def test_keep_raw_preserves_files_when_attach_is_blocked(tmp_path, monkeypatch):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    run_id, trace, result = record_script(tmp_path, PROG)
    assert result.returncode == 0, result.stderr
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    src = _write_raw(gpu, 100, [pack_anchor(_anchor(1000, 5000, span=0))],
                     footer=False)
    run_file = tmp_path / "run"
    run_file.write_text(f"done\n{run_id}\n0\n100\n")
    note = attach(gpu, run_file, keep_raw=True)
    assert "blocked" in note
    kept = tmp_path / "sdir" / "gpu-raw" / run_id / "gpu.100.bin"
    assert kept.is_file()
    assert kept.read_bytes() == src.read_bytes()
    meta = Trace.open(trace).meta
    assert meta["gpu_events_status"] == "blocked"
    assert meta.get("gpu_witness_limits", {}).get("raw_kept") is True
    text = "\n".join(gpu_event_lines(Trace.open(trace)))
    assert str(tmp_path / "sdir" / "gpu-raw" / run_id) in text


def test_gpu_run_keep_raw_on_blocked_unflushed_files(tmp_path, monkeypatch,
                                                    capsys):
    monkeypatch.setenv("SENSORIUM_DIR", str(tmp_path / "sdir"))
    monkeypatch.chdir(tmp_path)
    _force_injector(monkeypatch, tmp_path)
    real = __import__("subprocess").Popen

    def popen(cmd, *args, env=None, **kwargs):
        proc = real(cmd, *args, env=env, **kwargs)
        directory = (env or {}).get("SENSORIUM_GPU_WITNESS_DIR")
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)
            _write_raw(Path(directory), proc.pid,
                       [pack_anchor(_anchor(1000, 5000, span=0))],
                       footer=False)
        return proc

    monkeypatch.setattr("subprocess.Popen", popen)
    code = main(["gpu", "run", "--keep-raw", "--", "python3", "-c", "pass"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    run_id = _run_id(captured.out)
    meta = Trace.open(tmp_path / "sdir" / "traces" / f"{run_id}.db").meta
    assert meta["gpu_events_status"] == "blocked"
    kept = tmp_path / "sdir" / "gpu-raw" / run_id
    assert kept.is_dir()
    assert any(kept.glob("gpu.*.bin"))
    assert meta.get("gpu_witness_limits", {}).get("raw_kept") is True
    info = run_cli(["info", run_id], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")
    assert info.returncode == 0, info.stderr
    assert str(kept) in info.stdout


def test_gpu_show_does_not_duplicate_memcpy_or_memset_labels(
        tmp_path, monkeypatch):
    from tests.helpers import finalize_synthetic
    from tests.programs import synthetic
    from sensorium.store.reader import GpuEvent, GpuGap, GpuProc
    from tests.test_gpu_show import _write_gpu_tables, _summary

    w = synthetic(tmp_path, monkeypatch, run_id=RUN)
    finalize_synthetic(
        w, capabilities=_gpu_caps(),
        **_gpu_keys("recorded"),
        gpu_summary=_summary(),
        gpu_witness_limits={"raw_kept": False, "overflow_ns": 0, "hit": []},
        gpu_clock={"method": "anchor-interpolation", "max_anchor_span_ns": 20})
    w.close()
    path = tmp_path / "sdir" / "traces" / f"{RUN}.db"
    memcpy_key = json.dumps(
        {"copy_kind": "HtoD", "device": 0, "graph": False, "stream": 7},
        sort_keys=True, separators=(",", ":"))
    memset_key = json.dumps(
        {"device": 0, "graph": False, "stream": 7},
        sort_keys=True, separators=(",", ":"))
    _write_gpu_tables(
        path,
        events=[
            GpuEvent(id=1, pid=4242, kind="memcpy", key=memcpy_key, count=1,
                     total_ns=400, min_ns=400, max_ns=400, bytes=4096,
                     graph_count=0, first_obs_id=1, last_obs_id=1,
                     first_ts_ns=1000, last_ts_ns=1400, truncated=False),
            GpuEvent(id=2, pid=4242, kind="memset", key=memset_key, count=1,
                     total_ns=100, min_ns=100, max_ns=100, bytes=256,
                     graph_count=0, first_obs_id=2, last_obs_id=2,
                     first_ts_ns=1500, last_ts_ns=1600, truncated=False),
        ],
        gaps=[
            GpuGap(id=1, pid=4242, device_id=0, start_ts_ns=1400,
                   end_ts_ns=1500, dur_ns=100, before_kind="memcpy",
                   before_name="memcpy HtoD", after_kind="memset",
                   after_name="memset"),
        ],
        procs=[GpuProc(pid=4242, ppid=1, role="target", exe="engine",
                       loaded=True, cuda_initialized=True, flushed=True,
                       kernels=0, dropped=0, anchors=2)])
    result = run_cli(["gpu", "show", RUN], cwd=tmp_path,
                     sensorium_dir=tmp_path / "sdir")
    assert result.returncode == 0, result.stderr
    assert "memcpy memcpy" not in result.stdout
    assert "memset memset" not in result.stdout
    assert "before memcpy HtoD" in result.stdout
    assert "after memset" in result.stdout
    aggregates = result.stdout.split("gpu aggregates:", 1)[1].split(
        "gpu gaps:", 1)[0]
    assert "memset  memset" not in aggregates
    info = run_cli(["info", RUN], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")
    assert "memcpy memcpy" not in info.stdout
    assert "memset memset" not in info.stdout


def test_info_raw_kept_includes_directory_path(tmp_path, monkeypatch):
    _python_recorded(tmp_path, monkeypatch, raw_kept=True)
    info = run_cli(["info", RUN], cwd=tmp_path,
                   sensorium_dir=tmp_path / "sdir")
    assert info.returncode == 0, info.stderr
    raw = tmp_path / "sdir" / "gpu-raw" / RUN
    assert str(raw) in info.stdout
    shown = run_cli(["gpu", "show", RUN], cwd=tmp_path,
                    sensorium_dir=tmp_path / "sdir")
    assert str(raw) in shown.stdout
