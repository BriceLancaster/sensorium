"""Decode per-PID GPU witness files into bounded aggregates, gaps, and a summary.

Observation ids are this parser's own sequence, in file order within one
PID. They are not `events.id`. Host-side `sync`, `api` and `overhead`
records never count as GPU active time.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from sensorium.gpu.clock import UNALIGNED, anchor_quality, convert_interval
from sensorium.gpu.demangle import DemangleResult, demangle, demangler_used
from sensorium.gpu.format import (DecodeResult, copy_kind_name, decode_file,
                                  read_maps)
from sensorium.record.gpu_witness_keys import (
    GAP_BUCKETS, MAX_KEY_BYTES, canonical, clip_key, collapse_stream,
    gap_bucket, gaps_for, key_for, merge_intervals, union_ns)
from sensorium.store.reader import GpuEvent, GpuGap, GpuProc

MAX_KEYS = 512
MAX_GAPS = 32
MAX_FILE_BYTES = 1 * 1024 * 1024 * 1024
BUFFER_BYTES = 8 * 1024 * 1024

ACTIVE_KINDS = frozenset({"kernel", "memcpy", "memset"})


@dataclass
class PidFile:
    pid: int
    path: Path
    decoded: DecodeResult | None
    maps: dict
    role: str
    error: str | None = None


@dataclass
class ParseResult:
    events: list[GpuEvent]
    gaps: list[GpuGap]
    procs: list[GpuProc]
    overflow: int
    summary: dict
    clock: dict
    limits: dict
    detail: str
    included_pids: list[int]
    any_records: bool
    all_empty_incomplete: bool


@dataclass
class _Agg:
    pid: int
    kind: str
    key: str
    count: int
    total_ns: int
    min_ns: int
    max_ns: int
    bytes: int | None
    graph_count: int
    first_obs_id: int
    last_obs_id: int
    first_ts_ns: int
    last_ts_ns: int
    truncated: bool


@dataclass
class _Op:
    kind: str
    name: str
    device: int
    start_ts: int
    end_ts: int
    dur_ns: int
    aligned: bool


def discover_pid_files(gpu_dir: Path) -> list[tuple[int, Path]]:
    found = []
    if not gpu_dir.is_dir():
        return found
    for path in sorted(gpu_dir.glob("gpu.*.bin")):
        stem = path.name[len("gpu."):-len(".bin")]
        if stem.isdigit():
            found.append((int(stem), path))
    return found


def _maps_for(gpu_dir: Path, pid: int) -> dict:
    path = gpu_dir / f"gpu.{pid}.maps"
    if not path.is_file():
        return {}
    try:
        return read_maps(path)
    except OSError:
        return {}


def assign_roles(files: list[PidFile], target_pid: int | None) -> None:
    by_pid = {item.pid: item for item in files}
    parent = {}
    for item in files:
        ppid = None
        if item.decoded is not None:
            ppid = item.decoded.header.ppid
        if item.maps.get("ppid") is not None:
            ppid = item.maps["ppid"]
        parent[item.pid] = ppid

    def reaches_target(pid: int) -> bool:
        if target_pid is None:
            return False
        seen = set()
        cur = pid
        while cur is not None and cur not in seen:
            if cur == target_pid:
                return True
            seen.add(cur)
            cur = parent.get(cur)
            if cur is None:
                return False
            if cur not in by_pid and cur != target_pid:
                # Parent never loaded the injector. Keep walking only
                # while we still have a recorded ppid; without a maps
                # edge the chain stops.
                return False
        return False

    for item in files:
        if target_pid is not None and item.pid == target_pid:
            item.role = "target"
        elif reaches_target(item.pid):
            item.role = "descendant"
        else:
            item.role = "unattributed"


def load_pid_files(gpu_dir: Path, *, target_pid: int | None,
                   max_file_bytes: int = MAX_FILE_BYTES) -> list[PidFile]:
    files: list[PidFile] = []
    for pid, path in discover_pid_files(gpu_dir):
        maps = _maps_for(gpu_dir, pid)
        try:
            decoded = decode_file(path, max_file_bytes=max_file_bytes)
        except Exception as exc:  # noqa: BLE001 -- a bad file is not a crash
            files.append(PidFile(pid, path, None, maps, "unattributed",
                                 error=str(exc)))
            continue
        files.append(PidFile(pid, path, decoded, maps, "unattributed"))
    assign_roles(files, target_pid)
    return files


def parse_run(gpu_dir: Path, *, target_pid: int | None,
              max_keys: int = MAX_KEYS, max_key_bytes: int = MAX_KEY_BYTES,
              max_gaps: int = MAX_GAPS,
              max_file_bytes: int = MAX_FILE_BYTES,
              raw_kept: bool = False) -> ParseResult:
    files = load_pid_files(gpu_dir, target_pid=target_pid,
                           max_file_bytes=max_file_bytes)
    included = [f for f in files if f.role in ("target", "descendant")
                and f.decoded is not None]
    events: list[GpuEvent] = []
    gaps: list[GpuGap] = []
    procs: list[GpuProc] = []
    overflow = 0
    overflow_ns = 0
    records = 0
    unparsed = 0
    bytes_unread = 0
    stream_collapsed = False
    hit: list[str] = []
    demangle_results: list[DemangleResult] = []
    keys_recorded = 0
    complete = True
    dropped_known = True
    dropped_sum = 0
    unaligned_pids: list[int] = []
    memcpy_bytes: dict[str, int] = {}
    memcpy_ns: dict[str, int] = {}
    kernels = 0
    graph_kernels = 0
    sync_host_ns = 0
    active_sum_ns = 0
    active_union_ns = 0
    idle_ns = 0
    span_start = None
    span_end = None
    gap_histogram = {name: 0 for name, _ in GAP_BUCKETS}
    clock_anchors = []
    any_records = False
    included_with_activity_or_footer = 0

    for item in files:
        decoded = item.decoded
        if decoded is None:
            procs.append(GpuProc(
                pid=item.pid, ppid=item.maps.get("ppid"), role=item.role,
                exe=item.maps.get("exe"), loaded=1, cuda_initialized=0,
                flushed=0, kernels=0, dropped=None, anchors=0))
            continue
        activity_n = len(decoded.activity)
        if activity_n:
            any_records = True
        cuda_initialized = 1 if activity_n else 0
        if decoded.complete:
            # CUDA loaded the injector, so a flushed file is an initialized
            # process even when CUPTI reported no activity.
            cuda_initialized = 1
        ppid = decoded.header.ppid
        if item.maps.get("ppid") is not None:
            ppid = item.maps["ppid"]
        exe = decoded.header.exe or item.maps.get("exe") or None
        procs.append(GpuProc(
            pid=item.pid, ppid=ppid, role=item.role, exe=exe, loaded=1,
            cuda_initialized=cuda_initialized,
            flushed=1 if decoded.complete else 0,
            kernels=decoded.kernels_count, dropped=decoded.dropped,
            anchors=len(decoded.anchors)))
        if item.role == "unattributed":
            continue
        included_with_activity_or_footer += 1
        records += activity_n
        unparsed += decoded.unparsed
        bytes_unread += decoded.bytes_unread
        clock_anchors.extend(decoded.anchors)
        parsed = _parse_pid(
            item.pid, decoded, max_keys=max_keys, max_key_bytes=max_key_bytes,
            max_gaps=max_gaps)
        events.extend(parsed["events"])
        gaps.extend(parsed["gaps"])
        overflow += parsed["overflow"]
        overflow_ns += parsed["overflow_ns"]
        stream_collapsed = stream_collapsed or parsed["stream_collapsed"]
        keys_recorded += len(parsed["events"])
        demangle_results.extend(parsed["demangle"])
        if parsed["unaligned"]:
            unaligned_pids.append(item.pid)
        kernels += parsed["kernels"]
        graph_kernels += parsed["graph_kernels"]
        sync_host_ns += parsed["sync_host_ns"]
        for kind, value in parsed["memcpy_bytes"].items():
            memcpy_bytes[kind] = memcpy_bytes.get(kind, 0) + value
        for kind, value in parsed["memcpy_ns"].items():
            memcpy_ns[kind] = memcpy_ns.get(kind, 0) + value
        if parsed["aligned_ops"]:
            active_sum_ns += parsed["active_sum_ns"]
            active_union_ns += parsed["active_union_ns"]
            idle_ns += parsed["idle_ns"]
            if parsed["span_start"] is not None:
                span_start = (parsed["span_start"] if span_start is None
                              else min(span_start, parsed["span_start"]))
                span_end = (parsed["span_end"] if span_end is None
                            else max(span_end, parsed["span_end"]))
            for name, count in parsed["gap_histogram"].items():
                gap_histogram[name] += count

    complete, dropped_known, dropped_sum = _completeness(included)
    if overflow:
        hit.append("max_keys")
    if bytes_unread:
        hit.append("max_file_bytes")
        complete = False
    if any(ev.truncated for ev in events):
        hit.append("max_key_bytes")
    if len(gaps) > max_gaps * max(1, len({(g.pid, g.device_id) for g in gaps})):
        hit.append("max_gaps")

    # Keep only the longest `max_gaps` per pid/device; parse already did.
    gaps.sort(key=lambda g: (-g.dur_ns, g.pid, g.device_id, g.id))
    for index, gap in enumerate(gaps, start=1):
        gaps[index - 1] = GpuGap(
            id=index, pid=gap.pid, device_id=gap.device_id,
            start_ts_ns=gap.start_ts_ns, end_ts_ns=gap.end_ts_ns,
            dur_ns=gap.dur_ns, before_kind=gap.before_kind,
            before_name=gap.before_name, after_kind=gap.after_kind,
            after_name=gap.after_name)
    for index, row in enumerate(events, start=1):
        events[index - 1] = GpuEvent(
            id=index, pid=row.pid, kind=row.kind, key=row.key,
            count=row.count, total_ns=row.total_ns, min_ns=row.min_ns,
            max_ns=row.max_ns, bytes=row.bytes, graph_count=row.graph_count,
            first_obs_id=row.first_obs_id, last_obs_id=row.last_obs_id,
            first_ts_ns=row.first_ts_ns, last_ts_ns=row.last_ts_ns,
            truncated=row.truncated)

    span_ns = 0
    if span_start is not None and span_end is not None:
        span_ns = max(0, span_end - span_start)
    overlap = (active_sum_ns / active_union_ns) if active_union_ns else 0.0
    dropped = dropped_sum if dropped_known and included else None
    if not included:
        dropped = None
        complete = False

    summary = {
        "complete": bool(complete and included),
        "span_start_ts_ns": span_start,
        "span_end_ts_ns": span_end,
        "span_ns": span_ns,
        "active_union_ns": active_union_ns,
        "active_sum_ns": active_sum_ns,
        "idle_ns": idle_ns,
        "overlap_factor": overlap,
        "kernels": kernels,
        "graph_kernels": graph_kernels,
        "memcpy_bytes": memcpy_bytes,
        "memcpy_ns": memcpy_ns,
        "sync_host_ns": sync_host_ns,
        "gap_histogram": gap_histogram,
        "dropped": dropped,
        "pids_included": [f.pid for f in included],
    }
    clock = anchor_quality(clock_anchors)
    clock["anchors"] = len(clock_anchors)
    limits = {
        "max_keys": max_keys,
        "max_key_bytes": max_key_bytes,
        "max_gaps": max_gaps,
        "max_file_bytes": max_file_bytes,
        "buffer_bytes": BUFFER_BYTES,
        "hit": hit,
        "keys_recorded": keys_recorded,
        "records": records,
        "overflow_ns": overflow_ns,
        "stream_collapsed": stream_collapsed,
        "bytes_unread": bytes_unread,
        "unparsed": unparsed,
        "raw_kept": raw_kept,
        "demangler": demangler_used(demangle_results),
    }
    detail = _recorded_detail(
        complete=summary["complete"], dropped=dropped,
        unaligned_pids=unaligned_pids, overflow=overflow)
    all_empty_incomplete = bool(included) and all(
        (f.decoded is not None and not f.decoded.complete
         and not f.decoded.activity)
        for f in included)
    return ParseResult(
        events=events, gaps=gaps, procs=procs, overflow=overflow,
        summary=summary, clock=clock, limits=limits, detail=detail,
        included_pids=[f.pid for f in included],
        any_records=any_records or bool(included),
        all_empty_incomplete=all_empty_incomplete,
    )


def _cuda_initialized(decoded: DecodeResult) -> bool:
    """True when CUPTI delivered activity or the process flushed a footer."""
    return bool(decoded.activity) or decoded.complete


def _idle_wrapper(decoded: DecodeResult) -> bool:
    """Loaded injector, never initialized CUDA, wrote no GPU records."""
    return (not decoded.activity) and (not decoded.complete)


def _completeness(included: list[PidFile]) -> tuple[bool, bool, int]:
    """Complete flag, dropped-known flag, and dropped sum for included PIDs.

    A parent or sibling that loaded the injector but never initialized CUDA
    (`cuda_initialized=0`, no kernels/memcpy/memset/sync, no footer) does
    not spoil a sibling that did initialize CUDA. Completeness and dropped
    then come from the CUDA-initialized processes. If none initialized
    CUDA, every included file still has to flush, so a lone SIGKILL stays
    incomplete with dropped unknown.
    """
    if not included:
        return False, False, 0
    cuda = [item for item in included
            if item.decoded is not None and _cuda_initialized(item.decoded)]
    judged = cuda if cuda else included
    complete = True
    dropped_known = True
    dropped_sum = 0
    for item in judged:
        decoded = item.decoded
        if decoded is None:
            complete = False
            dropped_known = False
            continue
        if cuda and _idle_wrapper(decoded):
            continue
        if not decoded.complete:
            complete = False
        if decoded.dropped is None:
            dropped_known = False
        else:
            dropped_sum += decoded.dropped
    return complete, dropped_known, dropped_sum


def _recorded_detail(*, complete: bool, dropped: int | None,
                     unaligned_pids: list[int], overflow: int) -> str:
    parts = [
        "Observation ids on each aggregate are GPU witness observation ids "
        "in file order. They are not program event ids from the events table.",
        "Timings include CUPTI overhead. Alignment with program events is "
        "by clock, never by order.",
    ]
    if not complete:
        parts.append(
            "At least one process file has no complete footer, so records "
            "still buffered at exit are missing and the dropped count is "
            "unknown.")
    elif dropped is None:
        parts.append("The dropped-record count is unknown.")
    if unaligned_pids:
        named = ", ".join(str(pid) for pid in unaligned_pids)
        parts.append(
            f"PID {named} has GPU records and no clock anchor, so its times "
            "are unaligned.")
    if overflow:
        parts.append(
            f"Overflow {overflow} counts records whose new key arrived after "
            "the key cap. Their durations still count in the summary.")
    return " ".join(parts)


def _parse_pid(pid: int, decoded: DecodeResult, *, max_keys: int,
               max_key_bytes: int, max_gaps: int) -> dict:
    anchors = decoded.anchors
    unaligned = bool(decoded.activity) and not anchors
    groups: dict[tuple[str, str], _Agg] = {}
    order: list[tuple[str, str]] = []
    overflow = 0
    overflow_ns = 0
    stream_collapsed = False
    demangle_results: list[DemangleResult] = []
    ops: list[_Op] = []
    memcpy_bytes: dict[str, int] = {}
    memcpy_ns: dict[str, int] = {}
    kernels = 0
    graph_kernels = 0
    sync_host_ns = 0
    active_sum_ns = 0

    def resolve_name(mangled: str) -> DemangleResult:
        got = demangle(mangled)
        demangle_results.append(got)
        return got

    obs_id = 0
    for kind, rec in decoded.activity:
        obs_id += 1
        start_c = getattr(rec, "start")
        end_c = getattr(rec, "end")
        dur = max(0, int(end_c) - int(start_c))
        start_ts, end_ts = convert_interval(start_c, end_c, anchors)
        aligned = start_ts != UNALIGNED
        key_obj, nbytes, graph, op_name, device = key_for(
            kind, rec, decoded, resolve_name)
        key, truncated = clip_key(key_obj, max_key_bytes)
        ident = (kind, key)
        found = groups.get(ident)
        stored = True
        if found is not None:
            found.count += 1
            found.total_ns += dur
            found.min_ns = min(found.min_ns, dur)
            found.max_ns = max(found.max_ns, dur)
            if nbytes is not None:
                found.bytes = (found.bytes or 0) + nbytes
            found.graph_count += graph
            found.last_obs_id = obs_id
            if aligned:
                if found.first_ts_ns == UNALIGNED or start_ts < found.first_ts_ns:
                    found.first_ts_ns = start_ts
                if found.last_ts_ns == UNALIGNED or end_ts > found.last_ts_ns:
                    found.last_ts_ns = end_ts
            found.truncated = found.truncated or truncated
        elif len(groups) >= max_keys:
            collapsed = collapse_stream(key_obj)
            if collapsed is not None:
                stream_collapsed = True
                ckey, ctrunc = clip_key(collapsed, max_key_bytes)
                cident = (kind, ckey)
                found = groups.get(cident)
                if found is not None:
                    found.count += 1
                    found.total_ns += dur
                    found.min_ns = min(found.min_ns, dur)
                    found.max_ns = max(found.max_ns, dur)
                    if nbytes is not None:
                        found.bytes = (found.bytes or 0) + nbytes
                    found.graph_count += graph
                    found.last_obs_id = obs_id
                    found.truncated = found.truncated or ctrunc
                    stored = True
                elif _collapse_existing(groups, order, kind):
                    stream_collapsed = True
                    # After collapsing, retry the no-stream key.
                    found = groups.get(cident)
                    if found is not None:
                        found.count += 1
                        found.total_ns += dur
                        found.min_ns = min(found.min_ns, dur)
                        found.max_ns = max(found.max_ns, dur)
                        if nbytes is not None:
                            found.bytes = (found.bytes or 0) + nbytes
                        found.graph_count += graph
                        found.last_obs_id = obs_id
                        found.truncated = found.truncated or ctrunc
                    elif len(groups) < max_keys:
                        groups[cident] = _Agg(
                            pid=pid, kind=kind, key=ckey, count=1,
                            total_ns=dur, min_ns=dur, max_ns=dur,
                            bytes=nbytes, graph_count=graph,
                            first_obs_id=obs_id, last_obs_id=obs_id,
                            first_ts_ns=start_ts if aligned else UNALIGNED,
                            last_ts_ns=end_ts if aligned else UNALIGNED,
                            truncated=ctrunc)
                        order.append(cident)
                    else:
                        stored = False
                else:
                    stored = False
            else:
                stored = False
            if not stored:
                overflow += 1
                if kind in ACTIVE_KINDS:
                    overflow_ns += dur
        else:
            groups[ident] = _Agg(
                pid=pid, kind=kind, key=key, count=1, total_ns=dur,
                min_ns=dur, max_ns=dur, bytes=nbytes, graph_count=graph,
                first_obs_id=obs_id, last_obs_id=obs_id,
                first_ts_ns=start_ts if aligned else UNALIGNED,
                last_ts_ns=end_ts if aligned else UNALIGNED,
                truncated=truncated)
            order.append(ident)

        if kind == "kernel":
            kernels += 1
            graph_kernels += graph
        if kind == "memcpy":
            copy_kind = copy_kind_name(rec.copy_kind)
            memcpy_bytes[copy_kind] = memcpy_bytes.get(copy_kind, 0) + rec.bytes
            memcpy_ns[copy_kind] = memcpy_ns.get(copy_kind, 0) + dur
        if kind == "sync":
            sync_host_ns += dur
        if kind in ACTIVE_KINDS:
            active_sum_ns += dur
            ops.append(_Op(kind, op_name, device, start_ts, end_ts, dur,
                           aligned))

    events = [
        GpuEvent(
            id=0, pid=groups[ident].pid, kind=groups[ident].kind,
            key=groups[ident].key, count=groups[ident].count,
            total_ns=groups[ident].total_ns, min_ns=groups[ident].min_ns,
            max_ns=groups[ident].max_ns, bytes=groups[ident].bytes,
            graph_count=groups[ident].graph_count,
            first_obs_id=groups[ident].first_obs_id,
            last_obs_id=groups[ident].last_obs_id,
            first_ts_ns=groups[ident].first_ts_ns,
            last_ts_ns=groups[ident].last_ts_ns,
            truncated=groups[ident].truncated)
        for ident in order
    ]

    aligned_ops = [op for op in ops if op.aligned]
    gaps: list[GpuGap] = []
    gap_histogram = {name: 0 for name, _ in GAP_BUCKETS}
    active_union = 0
    idle = 0
    span_start = None
    span_end = None
    if aligned_ops and not unaligned:
        by_dev: dict[int, list[_Op]] = {}
        for op in aligned_ops:
            by_dev.setdefault(op.device, []).append(op)
        for device, dev_ops in by_dev.items():
            intervals = [(op.start_ts, op.end_ts) for op in dev_ops]
            merged = merge_intervals(intervals)
            union = union_ns(intervals)
            active_union += union
            first = min(op.start_ts for op in dev_ops)
            last = max(op.end_ts for op in dev_ops)
            span_start = first if span_start is None else min(span_start, first)
            span_end = last if span_end is None else max(span_end, last)
            idle += max(0, (last - first) - union)
            dev_gaps = gaps_for(pid, device, merged, dev_ops)
            for gap in dev_gaps:
                gap_histogram[gap_bucket(gap.dur_ns)] += 1
            dev_gaps.sort(key=lambda g: -g.dur_ns)
            gaps.extend(dev_gaps[:max_gaps])

    return {
        "events": events,
        "gaps": gaps,
        "overflow": overflow,
        "overflow_ns": overflow_ns,
        "stream_collapsed": stream_collapsed,
        "demangle": demangle_results,
        "unaligned": unaligned,
        "kernels": kernels,
        "graph_kernels": graph_kernels,
        "sync_host_ns": sync_host_ns,
        "memcpy_bytes": memcpy_bytes,
        "memcpy_ns": memcpy_ns,
        "active_sum_ns": active_sum_ns if aligned_ops else 0,
        "active_union_ns": active_union,
        "idle_ns": idle,
        "span_start": span_start,
        "span_end": span_end,
        "gap_histogram": gap_histogram,
        "aligned_ops": bool(aligned_ops) and not unaligned,
    }


def _collapse_existing(groups: dict, order: list, kind: str) -> bool:
    """Drop `stream` from stored keys of `kind` and merge. True if a slot freed."""
    changed = False
    new_groups: dict[tuple[str, str], _Agg] = {}
    new_order: list[tuple[str, str]] = []
    for ident in order:
        agg = groups[ident]
        if agg.kind != kind:
            new_groups[ident] = agg
            new_order.append(ident)
            continue
        try:
            obj = json.loads(agg.key)
        except json.JSONDecodeError:
            new_groups[ident] = agg
            new_order.append(ident)
            continue
        if not isinstance(obj, dict) or "stream" not in obj:
            new_groups[ident] = agg
            new_order.append(ident)
            continue
        collapsed = dict(obj)
        del collapsed["stream"]
        ckey = canonical(collapsed)
        cident = (kind, ckey)
        found = new_groups.get(cident)
        if found is None:
            agg.key = ckey
            new_groups[cident] = agg
            new_order.append(cident)
        else:
            found.count += agg.count
            found.total_ns += agg.total_ns
            found.min_ns = min(found.min_ns, agg.min_ns)
            found.max_ns = max(found.max_ns, agg.max_ns)
            if agg.bytes is not None:
                found.bytes = (found.bytes or 0) + agg.bytes
            found.graph_count += agg.graph_count
            found.last_obs_id = agg.last_obs_id
            found.truncated = found.truncated or agg.truncated
            if agg.first_ts_ns != UNALIGNED:
                if found.first_ts_ns == UNALIGNED or agg.first_ts_ns < found.first_ts_ns:
                    found.first_ts_ns = agg.first_ts_ns
            if agg.last_ts_ns != UNALIGNED:
                if found.last_ts_ns == UNALIGNED or agg.last_ts_ns > found.last_ts_ns:
                    found.last_ts_ns = agg.last_ts_ns
        changed = True
    if not changed:
        return False
    freed = len(groups) - len(new_groups)
    groups.clear()
    groups.update(new_groups)
    order[:] = new_order
    return freed > 0 or changed


