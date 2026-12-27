"""Show a recorded GPU witness: summary, processes, aggregates, gaps.

`info` already says whether a run was witnessed. This command is the
breakdown: per-process rows, aggregates filtered by kind and pid, and
the longest GPU-idle gaps. An unwitnessed, unavailable, blocked or
pending trace is refused in the same words `info` uses. None of those
states is zero kernels. Status `recorded` with zero kernels is a
measured zero and still prints `gpu_procs`.
"""
from __future__ import annotations

import json

from sensorium import paths
from sensorium.exit import ANSWERED, BAD_CALL, UNSETTLED
from sensorium.query.caps import require, witness_gap
from sensorium.query.fmt import more_note
from sensorium.query.gpu_events import _fmt_bytes, _fmt_ns, _summary_line
from sensorium.query.help import LIMIT_HELP, RUN_HELP
from sensorium.store.reader import Trace

KINDS = ("kernel", "memcpy", "memset", "sync", "api", "overhead")
KIND_HELP = ("keep GPU aggregates of this kind only: kernel, memcpy, "
             "memset, sync, api, or overhead")
PID_HELP = "keep aggregates, gaps and processes of this pid only"
DEFAULT_LIMIT = 50

_LEGACY = ("this trace does not declare capabilities.gpu_witness, so "
           "there is no gpu-event record to read; absence of the record "
           "is not a record of absence")

QUERY_EPILOG = "exit: 0 yes, 1 no, 2 fix the call, 3 change the recording"


def add_show_arguments(p) -> None:
    """Flags shared by `gpu show` and the MCP `gpu_show` parser."""
    p.add_argument("run", help=RUN_HELP)
    p.add_argument("--kind", default=None, choices=KINDS, help=KIND_HELP)
    p.add_argument("--pid", type=int, default=None, help=PID_HELP)
    p.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help=LIMIT_HELP)
    p.set_defaults(func=run)


def add_parser(sub) -> None:
    """Top-level `gpu_show`, the flat command MCP derives a tool from.

    `sensorium gpu show` is the nested CLI spelling of the same query.
    Both parsers share these arguments and `run`.
    """
    p = sub.add_parser(
        "gpu_show",
        help="show GPU witness aggregates, processes and idle gaps",
        description="The GPU witness summary, per-process rows, bounded "
                    "aggregates and the longest GPU-idle gaps of one "
                    "recorded run. An unwitnessed, unavailable, blocked "
                    "or pending trace is refused. That is not zero "
                    "kernels.",
        epilog=QUERY_EPILOG)
    add_show_arguments(p)


def add_nested_parser(sub) -> None:
    """`show` under `sensorium gpu`."""
    p = sub.add_parser(
        "show",
        help="show GPU witness aggregates, processes and idle gaps",
        description="The GPU witness summary, per-process rows, bounded "
                    "aggregates and the longest GPU-idle gaps of one "
                    "recorded run. An unwitnessed, unavailable, blocked "
                    "or pending trace is refused. That is not zero "
                    "kernels.",
        epilog=QUERY_EPILOG)
    add_show_arguments(p)


def run(args) -> int:
    if args.limit < 1:
        print(f"--limit must be >= 1 (got {args.limit}); "
              "there is no useful zero-row page")
        return BAD_CALL
    trace = Trace.open(paths.find_trace(args.run))
    refusal = _refusal(trace)
    if refusal:
        print(f"REFUSED: {refusal}")
        return UNSETTLED
    _print_recorded(trace, args)
    return ANSWERED


def _refusal(trace) -> str | None:
    """Why this trace cannot answer `gpu show`, or None when it can.

    Absent and false are both unwitnessed. Status `unavailable`,
    `blocked` and `pending` are not measured zeros. A recorded trace
    whose tables are missing is also a refusal: absence of the table
    is not zero kernels.
    """
    raw = trace.meta.get("capabilities")
    mentioned = isinstance(raw, dict) and "gpu_witness" in raw
    if not mentioned:
        return ("gpu show needs gpu_witness; "
                + witness_gap(trace, "gpu_witness", "gpu-event", _LEGACY)
                + "; nothing was checked")
    refused = require(trace, "gpu_witness", "gpu show")
    if refused:
        return refused
    if "gpu_events_status" not in trace.meta:
        return witness_gap(trace, "gpu_witness", "gpu-event", _LEGACY)
    status = trace.meta.get("gpu_events_status")
    if status != "recorded":
        backend = trace.meta.get("gpu_events_backend")
        detail = trace.meta.get("gpu_events_detail") or ""
        who = f" ({backend})" if backend else ""
        text = (f"gpu show cannot read a {status}{who} witness. "
                "Nothing was witnessed, and this is not zero kernels.")
        if detail:
            text = f"{text} {detail}"
        return text
    if trace.gpu_events() is None:
        return ("gpu show: the witness is recorded, but the gpu_events "
                "table is missing. Absence of the table is not zero "
                "kernels.")
    return None


def _print_recorded(trace, args) -> None:
    meta = trace.meta
    run_id = meta.get("run_id", trace.path.stem)
    print(f"run {run_id}  trace: {trace.path}")
    status = meta.get("gpu_events_status")
    backend = meta.get("gpu_events_backend")
    schema = meta.get("gpu_events_schema")
    overflow = meta.get("gpu_events_overflow")
    over = overflow if isinstance(overflow, int) else 0
    rows = trace.gpu_events() or []
    summary = meta.get("gpu_summary") or {}
    kernels = summary.get("kernels")
    kern = kernels if isinstance(kernels, int) else sum(
        row.count for row in rows if row.kind == "kernel")
    print(f"gpu events: {status} ({backend or 'an unnamed backend'}) "
          f"(schema {schema}). {len(rows)} aggregate(s), {kern} kernel(s), "
          f"overflow {over}.")
    if summary:
        print(_summary_line(summary))
    dropped = summary.get("dropped") if summary else None
    if dropped is None and summary:
        print("gpu dropped: unknown. A missing footer is not zero dropped.")
    elif isinstance(dropped, int) and dropped:
        print(f"gpu dropped: {dropped} CUPTI record(s) never written.")
    if summary and summary.get("complete") is False:
        print("gpu note: the record is incomplete. Records still buffered "
              "at exit are missing.")
    limits = meta.get("gpu_witness_limits") or {}
    hit = limits.get("hit") or []
    if hit:
        print("gpu cap: " + ", ".join(str(item) for item in hit) + ".")
    if over:
        overflow_ns = limits.get("overflow_ns", 0)
        print(f"gpu overflow: {over} record(s) past the key cap, "
              f"{_fmt_ns(overflow_ns)} still counted in the summary.")
    if limits.get("stream_collapsed"):
        print("gpu note: stream was collapsed on at least one aggregate key.")
    _print_raw(trace, limits)
    detail = meta.get("gpu_events_detail") or ""
    clock = meta.get("gpu_clock") or {}
    if detail:
        print(f"gpu note: {detail}")
    else:
        print("gpu note: timings include CUPTI overhead. Alignment with "
              "program events is by clock, never by order.")
    if clock:
        span = clock.get("max_anchor_span_ns")
        method = clock.get("method") or "anchor-interpolation"
        extra = f", max anchor span {_fmt_ns(span)}" if span is not None else ""
        print(f"gpu clock: {method}{extra}.")
    _print_procs(trace, args.pid)
    _print_aggregates(rows, args, over)
    _print_gaps(trace, args.pid)


def _print_raw(trace, limits: dict) -> None:
    if not limits.get("raw_kept"):
        return
    run_id = trace.meta.get("run_id", trace.path.stem)
    raw = paths.trace_root() / "gpu-raw" / run_id
    if raw.is_dir():
        print(f"gpu raw: kept at {raw}")
    else:
        print(f"gpu raw: raw_kept is true, but {raw} is missing.")


def _print_procs(trace, pid) -> None:
    procs = trace.gpu_procs()
    print("gpu processes:")
    if not procs:
        print("  none")
        return
    shown = [row for row in procs if pid is None or row.pid == pid]
    if not shown:
        print("  none matching --pid")
        return
    for row in shown:
        dropped = "unknown" if row.dropped is None else str(row.dropped)
        exe = row.exe or "-"
        ppid = "-" if row.ppid is None else str(row.ppid)
        print(f"  pid {row.pid}  ppid {ppid}  role {row.role}  exe {exe}  "
              f"loaded {int(row.loaded)}  "
              f"cuda_initialized {int(row.cuda_initialized)}  "
              f"flushed {int(row.flushed)}  kernels {row.kernels}  "
              f"dropped {dropped}  anchors {row.anchors}")


def _print_aggregates(rows, args, overflow: int) -> None:
    filtered = [row for row in rows
                if (args.kind is None or row.kind == args.kind)
                and (args.pid is None or row.pid == args.pid)]
    filtered.sort(key=lambda row: (-row.total_ns, row.pid, row.id))
    print("gpu aggregates:")
    if not filtered:
        print("  none")
        if overflow:
            print(f"  overflow {overflow}: records past the key cap are "
                  "not in this table.")
        return
    shown = filtered[:args.limit]
    for row in shown:
        print("  " + _aggregate_line(row))
    note = more_note(
        len(filtered), len(shown),
        _continue_cmd(args, len(filtered)))
    if note:
        print(note)
    truncated = sum(1 for row in filtered if row.truncated)
    if truncated:
        print(f"gpu truncated: {truncated} aggregate name(s) cut to the "
              "key-byte cap.")
    if overflow:
        print(f"gpu overflow: {overflow} record(s) past the key cap are "
              "not stored as aggregates.")


def _aggregate_line(row) -> str:
    key = _key(row.key)
    label = _aggregate_label(row.kind, key)
    parts = [
        f"{row.kind}  {label}",
        f"pid {row.pid}",
        f"count {row.count}",
        f"total {_fmt_ns(row.total_ns)}",
        f"min {_fmt_ns(row.min_ns)}",
        f"max {_fmt_ns(row.max_ns)}",
        f"graph {row.graph_count}",
    ]
    if row.bytes is not None:
        parts.append(f"bytes {_fmt_bytes(row.bytes)}")
    stream = key.get("stream")
    if stream is not None:
        parts.append(f"stream {stream}")
    if row.truncated:
        parts.append("truncated")
    return "  ".join(parts)


def _aggregate_label(kind: str, key: dict) -> str:
    if kind == "kernel":
        return str(key.get("name") or key.get("name_mangled") or "?")
    if kind == "memcpy":
        return str(key.get("copy_kind") or "?")
    if kind == "memset":
        device = key.get("device")
        return f"device {device}" if device is not None else "memset"
    if kind == "sync":
        return str(key.get("sync_type") or "?")
    if kind == "api":
        domain = key.get("domain") or "?"
        name = key.get("name") or "?"
        return f"{domain} {name}"
    if kind == "overhead":
        return str(key.get("overhead_kind") or "?")
    return "?"


def _print_gaps(trace, pid) -> None:
    gaps = trace.gpu_gaps() or []
    if pid is not None:
        gaps = [gap for gap in gaps if gap.pid == pid]
    gaps = sorted(gaps, key=lambda gap: (-gap.dur_ns, gap.id))
    print("gpu gaps:")
    if not gaps:
        print("  none")
        return
    for gap in gaps:
        before_kind = gap.before_kind or "?"
        before_name = gap.before_name or "?"
        after_kind = gap.after_kind or "?"
        after_name = gap.after_name or "?"
        print(f"  {_fmt_ns(gap.dur_ns)}  pid {gap.pid}  device {gap.device_id}  "
              f"before {before_kind} {before_name}  "
              f"after {after_kind} {after_name}")


def _key(text: str) -> dict:
    try:
        data = json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _continue_cmd(args, total: int) -> str:
    parts = ["sensorium", "gpu", "show", str(args.run), "--limit", str(total)]
    if args.kind:
        parts += ["--kind", args.kind]
    if args.pid is not None:
        parts += ["--pid", str(args.pid)]
    return " ".join(parts)
