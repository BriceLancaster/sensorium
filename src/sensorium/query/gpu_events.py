"""How `info` prints a GPU witness. Absent and failed are not zeros."""
from __future__ import annotations

from sensorium import paths
from sensorium.query.caps import witness_gap


def gpu_event_lines(trace) -> list[str]:
    """Lines for `info`. Empty when this trace does not mention the witness.

    Rust, TypeScript, C, and any trace recorded before the flag existed omit
    the key. They stay silent here. A Python trace writes the key false
    unless `--gpu-witness` was passed, and that prints as not witnessed.
    """
    meta = trace.meta
    caps = meta.get("capabilities")
    if not isinstance(caps, dict) or "gpu_witness" not in caps:
        return []
    if not caps.get("gpu_witness"):
        return [(
            "gpu events: not witnessed (capabilities.gpu_witness: false). "
            "Absence of the record is not a record of absence."
        )]
    if "gpu_events_status" not in meta:
        return ["gpu events: " + witness_gap(trace, "gpu_witness", "gpu-event", "")]
    status = meta.get("gpu_events_status")
    backend = meta.get("gpu_events_backend")
    detail = meta.get("gpu_events_detail") or ""
    who = f" ({backend})" if backend else ""
    if status != "recorded":
        text = f"gpu events: {status}{who}."
        if detail:
            text = f"{text} {detail}"
        lines = [text]
        raw = _raw_kept_line(trace, meta.get("gpu_witness_limits") or {})
        if raw:
            lines.append(raw)
        return lines
    overflow = meta.get("gpu_events_overflow")
    over = overflow if isinstance(overflow, int) else 0
    schema = meta.get("gpu_events_schema")
    rows = trace.gpu_events()
    summary = meta.get("gpu_summary") or {}
    kernels = summary.get("kernels")
    if rows is None:
        return [(
            f"gpu events: recorded with {backend or 'an unnamed backend'} "
            f"(schema {schema}). The gpu_events table is missing. "
            "Absence of the table is not zero kernels."
        )]
    kern = kernels if isinstance(kernels, int) else sum(
        row.count for row in rows if row.kind == "kernel")
    lines = [(
        f"gpu events: recorded with {backend or 'an unnamed backend'} "
        f"(schema {schema}). {len(rows)} aggregate(s), {kern} kernel(s), "
        f"overflow {over}."
    )]
    if summary:
        lines.append(_summary_line(summary))
        memcpy = _memcpy_line(summary)
        if memcpy:
            lines.append(memcpy)
    gaps = trace.gpu_gaps() or []
    if gaps:
        lines.append(_gaps_line(gaps))
    if over:
        limits = meta.get("gpu_witness_limits") or {}
        overflow_ns = limits.get("overflow_ns", 0)
        lines.append(
            f"gpu overflow: {over} record(s) past the key cap, "
            f"{_fmt_ns(overflow_ns)} still counted in the summary.")
    dropped = summary.get("dropped") if summary else None
    if dropped is None and summary:
        lines.append(
            "gpu dropped: unknown. A missing footer is not zero dropped.")
    elif isinstance(dropped, int) and dropped:
        lines.append(f"gpu dropped: {dropped} CUPTI record(s) never written.")
    if summary and summary.get("complete") is False:
        lines.append(
            "gpu note: the record is incomplete. Records still buffered at "
            "exit are missing.")
    limits = meta.get("gpu_witness_limits") or {}
    hit = limits.get("hit") or []
    if hit:
        names = ", ".join(str(item) for item in hit)
        lines.append(f"gpu cap: {names}.")
    raw = _raw_kept_line(trace, limits)
    if raw:
        lines.append(raw)
    if detail:
        lines.append(f"gpu note: {detail}")
    else:
        lines.append(
            "gpu note: timings include CUPTI overhead. Alignment with "
            "program events is by clock, never by order.")
    return lines


def _summary_line(summary: dict) -> str:
    span = _fmt_ns(summary.get("span_ns") or 0)
    active = _fmt_ns(summary.get("active_union_ns") or 0)
    idle = _fmt_ns(summary.get("idle_ns") or 0)
    overlap = summary.get("overlap_factor") or 0
    kernels = summary.get("kernels") or 0
    graph = summary.get("graph_kernels") or 0
    share = (100.0 * graph / kernels) if kernels else 0.0
    dropped = summary.get("dropped")
    dropped_s = "unknown" if dropped is None else str(dropped)
    return (f"gpu summary: span {span}, GPU active {active} (union), "
            f"idle {idle}, overlap {overlap:.1f}x, graph kernels {share:.1f}%, "
            f"dropped {dropped_s}.")


def _memcpy_line(summary: dict) -> str | None:
    nbytes = summary.get("memcpy_bytes") or {}
    ntime = summary.get("memcpy_ns") or {}
    if not nbytes and not ntime:
        return None
    parts = []
    for kind in sorted(set(nbytes) | set(ntime)):
        parts.append(
            f"{kind} {_fmt_bytes(nbytes.get(kind, 0))} "
            f"{_fmt_ns(ntime.get(kind, 0))}")
    return "gpu memcpy: " + ", ".join(parts) + "."


def _raw_kept_line(trace, limits: dict) -> str | None:
    if not limits.get("raw_kept"):
        return None
    raw = paths.trace_root() / "gpu-raw" / (
        trace.meta.get("run_id", trace.path.stem))
    if raw.is_dir():
        return f"gpu raw: kept at {raw}"
    return f"gpu raw: raw_kept is true, but {raw} is missing."


def gap_endpoint(kind, name) -> str:
    """Kind and label without repeating a name that already starts with kind."""
    kind_s = kind or "?"
    name_s = name or ""
    if not name_s or name_s == "?":
        return kind_s
    if name_s == kind_s or name_s.startswith(kind_s + " "):
        return name_s
    return f"{kind_s} {name_s}"


def _gaps_line(gaps) -> str:
    shown = []
    for gap in gaps[:3]:
        before = gap_endpoint(gap.before_kind, gap.before_name)
        after = gap_endpoint(gap.after_kind, gap.after_name)
        shown.append(f"{_fmt_ns(gap.dur_ns)} after {before} before {after}")
    extra = len(gaps) - len(shown)
    text = "gpu gaps: " + "; ".join(shown)
    if extra:
        text += f"; and {extra} more"
    return text + "."


def _fmt_ns(ns) -> str:
    try:
        value = int(ns)
    except (TypeError, ValueError):
        return "?"
    if value < 0:
        return "unaligned"
    if value < 1_000:
        return f"{value} ns"
    if value < 1_000_000:
        return f"{value / 1_000:.1f} us"
    if value < 1_000_000_000:
        return f"{value / 1_000_000:.1f} ms"
    return f"{value / 1_000_000_000:.2f} s"


def _fmt_bytes(n) -> str:
    try:
        value = int(n)
    except (TypeError, ValueError):
        return "?"
    if value < 1024:
        return f"{value} B"
    if value < 1024 ** 2:
        return f"{value / 1024:.2f} KiB"
    return f"{value / (1024 ** 2):.2f} MiB"
