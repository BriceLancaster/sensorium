"""Keys, interval union, and idle-gap helpers for the GPU witness parser.

Split out of `gpu_witness_parse.py` at the repository's 800-line ceiling.
"""
from __future__ import annotations

import json

from sensorium.gpu.format import NO_STREAM, DecodeResult, copy_kind_name
from sensorium.store.reader import GpuGap

MAX_KEY_BYTES = 240

SYNC_TYPE_NAMES = {
    0: "UNKNOWN",
    1: "EVENT_SYNCHRONIZE",
    2: "STREAM_WAIT_EVENT",
    3: "STREAM_SYNCHRONIZE",
    4: "CONTEXT_SYNCHRONIZE",
}

OVERHEAD_KIND_NAMES = {
    0: "UNKNOWN",
    1: "DRIVER_COMPILER",
    1 << 16: "BUFFER_FLUSH",
    (1 << 16) + 1: "INSTRUMENTATION",
    (1 << 16) + 2: "RESOURCE",
}

GAP_BUCKETS = (
    ("lt_10us", 10_000),
    ("10_100us", 100_000),
    ("100us_1ms", 1_000_000),
    ("1_10ms", 10_000_000),
    ("ge_10ms", None),
)


def canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _fits(obj: dict, max_bytes: int) -> bool:
    return _utf8_len(canonical(obj)) <= max_bytes


def _clip_field_exact(obj: dict, field_name: str, max_bytes: int) -> bool:
    """Shrink `field_name` to the longest prefix that keeps the key in budget."""
    original = obj.get(field_name)
    if not isinstance(original, str):
        return _fits(obj, max_bytes)
    if _fits(obj, max_bytes):
        return True
    lo, hi = 0, len(original)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = original[:mid] + ("..." if mid < len(original) else "")
        trial = dict(obj)
        trial[field_name] = candidate
        if _fits(trial, max_bytes):
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        obj[field_name] = "..."
        return _fits(obj, max_bytes)
    obj[field_name] = best
    return True


def _strip_void(name: str) -> str:
    return name[5:] if name.startswith("void ") else name


_ANON_NAMESPACE = "(anonymous namespace)"
_TRAILING_NAME_QUALIFIERS = (
    "&&",
    "&",
    "const",
    "volatile",
    "noexcept",
    "__restrict__",
    "__restrict",
    "restrict",
)


def _rstrip_name_qualifiers(name: str) -> str:
    """Drop trailing cv-/ref-qualifiers that can follow a parameter list."""
    text = name.rstrip()
    while True:
        cut = None
        for qual in _TRAILING_NAME_QUALIFIERS:
            if not text.endswith(qual):
                continue
            head = text[: -len(qual)]
            if qual[0].isalnum() or qual[0] == "_":
                if head and (head[-1].isalnum() or head[-1] == "_"):
                    continue
            cut = head.rstrip()
            break
        if cut is None:
            return text
        text = cut


def _trailing_param_open(name: str) -> int | None:
    """Index of `(` opening a trailing balanced parameter list, or None."""
    if not name.endswith(")"):
        return None
    depth = 0
    for index in range(len(name) - 1, -1, -1):
        char = name[index]
        if char == ")":
            depth += 1
        elif char == "(":
            depth -= 1
            if depth == 0:
                return index
            if depth < 0:
                return None
    return None


def _template_head(name: str) -> str:
    """Qualified symbol plus template arguments, without the parameter list.

    Only the trailing function parameter list is removed. `(anonymous
    namespace)`, parenthesized expressions inside `<...>`, and a name with
    no parameter list stay intact.
    """
    core = _rstrip_name_qualifiers(name)
    start = _trailing_param_open(core)
    if start is None:
        return name
    if core[start:] == _ANON_NAMESPACE:
        return name
    return name[:start].rstrip()


def clip_key(obj: dict, max_bytes: int = MAX_KEY_BYTES) -> tuple[str, bool]:
    """Fit a canonical key into `max_bytes`.

    Kernel keys keep `name` readable: `name_mangled` is shortened first,
    then a leading `void ` and the parameter list, and only then is `name`
    clipped. Each cut uses the exact remaining byte budget, not repeated
    halving. `MAX_KEY_BYTES` stays 240.
    """
    text = canonical(obj)
    if _utf8_len(text) <= max_bytes:
        return text, False
    clipped = dict(obj)
    name = clipped.get("name")
    mangled = clipped.get("name_mangled")
    if isinstance(name, str) and isinstance(mangled, str):
        if not _clip_field_exact(clipped, "name_mangled", max_bytes):
            clipped["name_mangled"] = "..."
        if _fits(clipped, max_bytes):
            return canonical(clipped), True
        stripped = _strip_void(clipped["name"])
        if stripped != clipped["name"]:
            clipped["name"] = stripped
            if _fits(clipped, max_bytes):
                return canonical(clipped), True
        head = _template_head(clipped["name"])
        if head != clipped["name"]:
            clipped["name"] = head
            if _fits(clipped, max_bytes):
                return canonical(clipped), True
        _clip_field_exact(clipped, "name", max_bytes)
        if _fits(clipped, max_bytes):
            return canonical(clipped), True
    for field_name in ("name", "name_mangled", "sync_type", "overhead_kind"):
        if field_name not in clipped:
            continue
        _clip_field_exact(clipped, field_name, max_bytes)
        if _fits(clipped, max_bytes):
            return canonical(clipped), True
    tiny = {"kind": str(obj.get("kind", "?")), "cut": True}
    return canonical(tiny), True


def union_ns(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    total = 0
    cur_s, cur_e = ordered[0]
    for start, end in ordered[1:]:
        if start <= cur_e:
            if end > cur_e:
                cur_e = end
            continue
        total += max(0, cur_e - cur_s)
        cur_s, cur_e = start, end
    total += max(0, cur_e - cur_s)
    return total


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    out = [ordered[0]]
    for start, end in ordered[1:]:
        last_s, last_e = out[-1]
        if start <= last_e:
            out[-1] = (last_s, max(last_e, end))
        else:
            out.append((start, end))
    return out


def gap_bucket(dur_ns: int) -> str:
    for name, limit in GAP_BUCKETS:
        if limit is None or dur_ns < limit:
            return name
    return "ge_10ms"


def dur_ns(start: int, end: int) -> int:
    return max(0, int(end) - int(start))


def stream_or_none(stream: int) -> int | None:
    return None if stream == NO_STREAM else int(stream)


def sync_name(sync_type: int) -> str:
    return SYNC_TYPE_NAMES.get(int(sync_type), f"TYPE_{int(sync_type)}")


def overhead_name(kind: int) -> str:
    return OVERHEAD_KIND_NAMES.get(int(kind), f"KIND_{int(kind)}")


def api_domain(domain: int) -> str:
    if domain == 1:
        return "runtime"
    if domain == 2:
        return "driver"
    return f"domain_{int(domain)}"


def collapse_stream(key_obj: dict) -> dict | None:
    if "stream" not in key_obj:
        return None
    out = dict(key_obj)
    del out["stream"]
    return out


def key_for(kind: str, rec, decoded: DecodeResult, resolve_name):
    if kind == "kernel":
        mangled = rec.name_mangled or decoded.names.get(rec.name_index, "")
        got = resolve_name(mangled)
        key = {
            "name": got.name,
            "name_mangled": got.name_mangled,
            "device": rec.device,
            "stream": rec.stream,
            "graph": bool(rec.graph_id),
        }
        return key, None, 1 if rec.graph_id else 0, got.name, rec.device
    if kind == "memcpy":
        copy_kind = copy_kind_name(rec.copy_kind)
        key = {
            "copy_kind": copy_kind,
            "device": rec.device,
            "stream": rec.stream,
            "graph": bool(rec.graph_id),
        }
        return (key, rec.bytes, 1 if rec.graph_id else 0,
                f"memcpy {copy_kind}", rec.device)
    if kind == "memset":
        key = {
            "device": rec.device,
            "stream": rec.stream,
            "graph": bool(rec.graph_id),
        }
        return key, rec.bytes, 1 if rec.graph_id else 0, "memset", rec.device
    if kind == "sync":
        key = {
            "sync_type": sync_name(rec.sync_type),
            "stream": stream_or_none(rec.stream),
        }
        return key, None, 0, sync_name(rec.sync_type), 0
    if kind == "api":
        key = {
            "domain": api_domain(rec.domain),
            "name": f"cbid:{rec.cbid}",
        }
        return key, None, 0, key["name"], 0
    key = {"overhead_kind": overhead_name(rec.kind)}
    return key, None, 0, key["overhead_kind"], 0


def gaps_for(pid: int, device: int, merged: list[tuple[int, int]],
             ops) -> list[GpuGap]:
    gaps = []
    for i in range(len(merged) - 1):
        start = merged[i][1]
        end = merged[i + 1][0]
        dur = end - start
        if dur <= 0:
            continue
        before = op_ending_at(ops, start)
        after = op_starting_at(ops, end)
        gaps.append(GpuGap(
            id=0, pid=pid, device_id=device, start_ts_ns=start,
            end_ts_ns=end, dur_ns=dur,
            before_kind=None if before is None else before.kind,
            before_name=None if before is None else before.name,
            after_kind=None if after is None else after.kind,
            after_name=None if after is None else after.name,
        ))
    return gaps


def op_ending_at(ops, ts: int):
    found = [op for op in ops if op.end_ts == ts]
    if not found:
        found = [op for op in ops if op.end_ts <= ts]
        if not found:
            return None
        return max(found, key=lambda op: op.end_ts)
    return found[-1]


def op_starting_at(ops, ts: int):
    found = [op for op in ops if op.start_ts == ts]
    if not found:
        found = [op for op in ops if op.start_ts >= ts]
        if not found:
            return None
        return min(found, key=lambda op: op.start_ts)
    return found[0]
