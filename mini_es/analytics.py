"""Aggregations over doc values.

Every aggregation works in three steps, so partial results from different
segments (and later, different shards) combine exactly:

    collect(segment, docs) -> partial     docs = matching local doc ids (sorted ndarray)
    merge([partials])      -> partial     associative + commutative
    finalize(partial)      -> JSON-able result

Partials are plain data (dict / numbers / HLL sketch) with no engine references.
avg is carried as (sum, count), cardinality as a mergeable HLL++ sketch, buckets
as {key: {doc_count, sub-partials}}.

Spec format follows Elasticsearch:
  {"by_brand": {"terms": {"field": "brand", "size": 5},
                "aggs": {"avg_price": {"avg": {"field": "price"}}}}}
"""
import math
import re

import numpy as np

from . import dates
from .hll import HyperLogLogPlusPlus, hash_float64, hash_int64
from .tdigest import TDigest

NUMERIC = ("int", "float", "date")
RESERVED = ("key", "doc_count", "key_as_string", "from", "to", "from_as_string", "to_as_string")
SINGLE_VALUE = ("sum", "avg", "min", "max", "value_count", "cardinality")
DEFAULT_PERCENTS = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)
PARENT_PIPELINES = ("cumulative_sum", "derivative")          # run inside a histogram / date_histogram
SIBLING_PIPELINES = ("sum_bucket", "avg_bucket", "min_bucket", "max_bucket", "stats_bucket")
MAX_DEPTH = 5


def _py(x):
    return x.item() if isinstance(x, np.generic) else x


def _check(params, allowed, kind):
    if not isinstance(params, dict):
        raise ValueError(f"'{kind}' aggregation needs an object of parameters")
    extra = set(params) - set(allowed)
    if extra:
        raise ValueError(f"unknown parameter(s) {sorted(extra)} for '{kind}' aggregation")


def _field(params, kind, schema, allowed_types):
    f = params.get("field")
    if not isinstance(f, str) or not f:
        raise ValueError(f"'{kind}' aggregation needs a 'field'")
    typ = schema.get(f)
    if typ is None:
        raise ValueError(f"'{kind}' aggregation: '{f}' is not a doc-values field (declare it in doc_values)")
    if typ not in allowed_types:
        raise ValueError(f"'{kind}' aggregation does not support {typ} field '{f}' "
                         f"(needs {'/'.join(allowed_types)})")
    return f, typ


class Agg:
    typ = ""
    pipeline = False        # pipeline aggs only post-process finalized results: nothing to collect or ship

    def __init__(self, name: str, subs: dict):
        self.name, self.subs = name, subs

    def empty(self):
        raise NotImplementedError

    def collect(self, seg, docs):
        raise NotImplementedError

    def merge(self, parts):
        raise NotImplementedError

    def finalize(self, partial):
        raise NotImplementedError

    # Partials cross process boundaries when shards are remote: to_wire() must give plain
    # JSON-able data and from_wire() must invert it exactly.
    def to_wire(self, partial):
        return partial

    def from_wire(self, wire):
        return wire


# ------------------------------------------------------------------- metrics
def _numeric_present(seg, field, docs):
    vals, present = seg.dv_numeric(field)
    return vals[docs][present[docs]]


class NumericMetric(Agg):
    """sum | avg | min | max | stats over int/float/date fields."""

    def __init__(self, name, kind, field, ftype):
        super().__init__(name, {})
        self.typ, self.field, self.ftype = kind, field, ftype

    def empty(self):
        return {"count": 0, "sum": 0.0, "min": None, "max": None}

    def collect(self, seg, docs):
        v = _numeric_present(seg, self.field, docs)
        if len(v) == 0:
            return self.empty()
        return {"count": int(len(v)), "sum": float(v.sum(dtype=np.float64)),
                "min": _py(v.min()), "max": _py(v.max())}

    def merge(self, parts):
        out = self.empty()
        for p in parts:
            out["count"] += p["count"]
            out["sum"] += p["sum"]
            for k, fn in (("min", min), ("max", max)):
                if p[k] is not None:
                    out[k] = p[k] if out[k] is None else fn(out[k], p[k])
        return out

    def _val(self, x):
        return x

    def finalize(self, p):
        avg = p["sum"] / p["count"] if p["count"] else None
        if self.typ == "sum":
            return {"value": p["sum"]}
        if self.typ == "avg":
            return {"value": avg}
        if self.typ in ("min", "max"):
            v = p[self.typ]
            out = {"value": v}
            if self.ftype == "date" and v is not None:
                out["value_as_string"] = dates.format_millis(v)
            return out
        return {"count": p["count"], "min": p["min"], "max": p["max"], "avg": avg, "sum": p["sum"]}


class ValueCount(Agg):
    typ = "value_count"

    def __init__(self, name, field, ftype):
        super().__init__(name, {})
        self.field, self.ftype = field, ftype

    def empty(self):
        return 0

    def collect(self, seg, docs):
        if self.ftype == "keyword":
            _, ords = seg.dv_keyword(self.field)
            return int((ords[docs] >= 0).sum())
        _, present = seg.dv_numeric(self.field)
        return int(present[docs].sum())

    def merge(self, parts):
        return sum(parts)

    def finalize(self, p):
        return {"value": p}


class Cardinality(Agg):
    """Approximate distinct count via HyperLogLog++ (exact below precision_threshold)."""
    typ = "cardinality"

    def __init__(self, name, field, ftype, threshold):
        super().__init__(name, {})
        self.field, self.ftype, self.threshold = field, ftype, threshold

    def _new(self):
        return HyperLogLogPlusPlus(self.threshold)

    def empty(self):
        return self._new()

    def collect(self, seg, docs):
        sk = self._new()
        if self.ftype == "keyword":
            _, ords = seg.dv_keyword(self.field)
            used = np.unique(ords[docs])
            used = used[used >= 0]
            if len(used):   # per-term hashes are cached on the segment, so this is one array lookup
                sk.add_hashes(seg.keyword_hashes(self.field)[used])
        else:
            v = _numeric_present(seg, self.field, docs)
            if len(v):
                u = np.unique(v)
                sk.add_hashes(hash_float64(u) if self.ftype == "float" else hash_int64(u))
        return sk

    def merge(self, parts):
        out = self._new()
        for p in parts:
            out.merge_from(p)
        return out

    def finalize(self, p):
        return {"value": p.cardinality()}

    def to_wire(self, partial):
        return partial.to_dict()

    def from_wire(self, wire):
        return HyperLogLogPlusPlus.from_dict(wire)


class _DigestAgg(Agg):
    """Shared plumbing for aggregations whose partial is a mergeable t-digest."""

    def __init__(self, name, field, ftype, compression):
        super().__init__(name, {})
        self.field, self.ftype, self.compression = field, ftype, compression

    def _new(self):
        return TDigest(self.compression)

    def empty(self):
        return self._new()

    def collect(self, seg, docs):
        d = self._new()
        v = _numeric_present(seg, self.field, docs)
        if len(v):
            d.add_values(v.astype(np.float64))
        return d

    def merge(self, parts):
        out = self._new()
        for p in parts:
            out.merge_from(p)
        return out

    def to_wire(self, partial):
        return partial.to_dict()

    def from_wire(self, wire):
        return TDigest.from_dict(wire)


def pct_key(x: float) -> str:
    """Key used for a percent / value in results and in buckets_path: 50 -> '50.0'."""
    return str(float(x))


class Percentiles(_DigestAgg):
    """Percentiles via a mergeable t-digest: exact while small, a few tenths of a percent of rank error after."""
    typ = "percentiles"

    def __init__(self, name, field, ftype, percents, compression):
        super().__init__(name, field, ftype, compression)
        self.percents = percents

    def finalize(self, p):
        return {"values": {pct_key(pc): (None if p.count == 0 else p.quantile(pc / 100.0))
                           for pc in self.percents}}


class PercentileRanks(_DigestAgg):
    """For each value, the percent of docs at or below it."""
    typ = "percentile_ranks"

    def __init__(self, name, field, ftype, values, compression):
        super().__init__(name, field, ftype, compression)
        self.values = values

    def finalize(self, p):
        out = {}
        for v in self.values:
            r = p.rank(float(v))
            out[pct_key(v)] = None if r is None else r * 100.0
        return {"values": out}


# ------------------------------------------------------------------- buckets
class BucketAgg(Agg):
    def __init__(self, name, field, ftype, subs, max_buckets):
        self.pipes = {n: a for n, a in subs.items() if a.pipeline}       # post-processing only
        super().__init__(name, {n: a for n, a in subs.items() if not a.pipeline})
        self.field, self.ftype, self.max_buckets = field, ftype, max_buckets

    def empty(self):
        return {}

    def _assign(self, seg, docs):
        """-> (docs that fall in some bucket, raw bucket id per doc, raw id -> bucket key)."""
        raise NotImplementedError

    def _bucket(self, n, sub_docs, seg):
        return {"doc_count": n, "subs": {nm: a.collect(seg, sub_docs) for nm, a in self.subs.items()}}

    def collect(self, seg, docs):
        kdocs, kvals, decode = self._assign(seg, docs)
        out: dict = {}
        if len(kdocs) == 0:
            return out
        if not self.subs:
            u, c = np.unique(kvals, return_counts=True)
            if len(u) > self.max_buckets:
                raise ValueError(f"too many buckets ({len(u)} > {self.max_buckets}) in '{self.name}'")
            for raw, n in zip(u.tolist(), c.tolist()):
                out[decode(raw)] = {"doc_count": n, "subs": {}}
            return out
        order = np.argsort(kvals, kind="stable")          # docs stay sorted within each bucket
        sk, sd = kvals[order], kdocs[order]
        u, starts = np.unique(sk, return_index=True)
        if len(u) > self.max_buckets:
            raise ValueError(f"too many buckets ({len(u)} > {self.max_buckets}) in '{self.name}'")
        ends = starts[1:].tolist() + [len(sk)]
        for raw, s, e in zip(u.tolist(), starts.tolist(), ends):
            out[decode(raw)] = self._bucket(e - s, sd[s:e], seg)
        return out

    def merge(self, parts):
        acc: dict = {}
        for p in parts:
            for k, b in p.items():
                cur = acc.get(k)
                if cur is None:
                    acc[k] = {"doc_count": b["doc_count"], "subs": {n: [sp] for n, sp in b["subs"].items()}}
                else:
                    cur["doc_count"] += b["doc_count"]
                    for n, sp in b["subs"].items():
                        cur["subs"].setdefault(n, []).append(sp)
        if len(acc) > self.max_buckets:
            raise ValueError(f"too many buckets ({len(acc)} > {self.max_buckets}) in '{self.name}'")
        for b in acc.values():
            b["subs"] = {n: self.subs[n].merge(lst) for n, lst in b["subs"].items()}
        return acc

    def _empty_bucket(self):
        return {"doc_count": 0, "subs": {n: a.empty() for n, a in self.subs.items()}}

    def to_wire(self, partial):                 # JSON objects can't have int keys: use [key, bucket] pairs
        return [[k, {"doc_count": b["doc_count"],
                     "subs": {n: self.subs[n].to_wire(sp) for n, sp in b["subs"].items()}}]
                for k, b in partial.items()]

    def from_wire(self, wire):
        return {k: {"doc_count": b["doc_count"],
                    "subs": {n: self.subs[n].from_wire(sp) for n, sp in b["subs"].items()}}
                for k, b in wire}

    def _finish(self, rendered: list) -> dict:
        """Run parent pipelines (cumulative_sum, derivative) over the rendered, ordered buckets."""
        for pipe in self.pipes.values():
            pipe.apply_parent(rendered)
        return {"buckets": rendered}

    def _render(self, key_fields: dict, b: dict) -> dict:
        out = dict(key_fields)
        out["doc_count"] = b["doc_count"]
        for n, a in self.subs.items():
            out[n] = a.finalize(b["subs"][n])
        return out


class Terms(BucketAgg):
    typ = "terms"

    def __init__(self, name, field, ftype, subs, max_buckets, size, order, min_doc_count):
        super().__init__(name, field, ftype, subs, max_buckets)
        self.size, self.order, self.min_doc_count = size, order, min_doc_count

    def _assign(self, seg, docs):
        if self.ftype == "keyword":
            terms, ords = seg.dv_keyword(self.field)
            o = ords[docs]
            ok = o >= 0
            return docs[ok], o[ok], lambda raw: terms[raw]
        vals, present = seg.dv_numeric(self.field)
        sel = present[docs]
        return docs[sel], vals[docs][sel], lambda raw: raw

    def finalize(self, p):
        items = [kb for kb in p.items() if kb[1]["doc_count"] >= self.min_doc_count]
        total = sum(b["doc_count"] for _, b in items)
        by, direction = self.order
        desc = direction == "desc"
        items.sort(key=lambda kb: kb[0])                   # key asc = the tie-break for everything
        if by == "_count":
            items.sort(key=lambda kb: kb[1]["doc_count"], reverse=desc)
        elif by == "_key":
            items.sort(key=lambda kb: kb[0], reverse=desc)
        else:                                              # order by a single-value metric sub-agg
            sub = self.subs[by]
            keyed = [(sub.finalize(b["subs"][by])["value"], k, b) for k, b in items]
            have = [x for x in keyed if x[0] is not None]
            miss = [(k, b) for v, k, b in keyed if v is None]
            have.sort(key=lambda x: x[0], reverse=desc)
            items = [(k, b) for _, k, b in have] + miss
        top = items[: self.size]
        return {"doc_count_error_upper_bound": 0,
                "sum_other_doc_count": total - sum(b["doc_count"] for _, b in top),
                "buckets": self._finish([self._render({"key": k}, b) for k, b in top])["buckets"]}


class Histogram(BucketAgg):
    typ = "histogram"

    def __init__(self, name, field, ftype, subs, max_buckets, interval, offset, min_doc_count):
        super().__init__(name, field, ftype, subs, max_buckets)
        self.interval, self.offset, self.min_doc_count = interval, offset, min_doc_count

    def _assign(self, seg, docs):
        vals, present = seg.dv_numeric(self.field)
        sel = present[docs]
        v = vals[docs][sel].astype(np.float64)
        idx = np.floor((v - self.offset) / self.interval).astype(np.int64)
        return docs[sel], idx, lambda raw: raw             # bucket id = integer step index

    def _key(self, i):
        k = i * self.interval + self.offset
        return round(k, 12) if isinstance(k, float) else k

    def finalize(self, p):
        if not p:
            return {"buckets": []}
        lo, hi = min(p), max(p)
        ids = sorted(p)
        if self.min_doc_count == 0:                        # fill the gaps between min and max
            if hi - lo + 1 > self.max_buckets:
                raise ValueError(f"too many buckets in '{self.name}': use a larger interval")
            ids = range(lo, hi + 1)
        out = []
        for i in ids:
            b = p.get(i) or self._empty_bucket()
            if b["doc_count"] >= self.min_doc_count:
                out.append(self._render({"key": self._key(i)}, b))
        return self._finish(out)


class DateHistogram(BucketAgg):
    typ = "date_histogram"

    def __init__(self, name, field, ftype, subs, max_buckets, unit, fixed_ms, min_doc_count):
        super().__init__(name, field, ftype, subs, max_buckets)
        self.unit, self.fixed_ms, self.min_doc_count = unit, fixed_ms, min_doc_count

    def _assign(self, seg, docs):
        vals, present = seg.dv_numeric(self.field)
        sel = present[docs]
        v = vals[docs][sel]
        keys = (v // self.fixed_ms) * self.fixed_ms if self.fixed_ms else dates.calendar_floor(v, self.unit)
        return docs[sel], keys, lambda raw: raw            # bucket key = bucket start in epoch millis

    def _next(self, k):
        return k + self.fixed_ms if self.fixed_ms else dates.next_calendar_bucket(k, self.unit)

    def finalize(self, p):
        if not p:
            return {"buckets": []}
        keys = sorted(p)
        if self.min_doc_count == 0:
            keys, k = [], min(p)
            while k <= max(p):
                keys.append(k)
                if len(keys) > self.max_buckets:
                    raise ValueError(f"too many buckets in '{self.name}': use a larger interval")
                k = self._next(k)
        out = []
        for k in keys:
            b = p.get(k) or self._empty_bucket()
            if b["doc_count"] >= self.min_doc_count:
                out.append(self._render({"key": k, "key_as_string": dates.format_millis(k)}, b))
        return self._finish(out)


class Range(BucketAgg):
    """Possibly-overlapping [from, to) buckets, returned in the order given."""
    typ = "range"

    def __init__(self, name, field, ftype, subs, max_buckets, ranges):
        super().__init__(name, field, ftype, subs, max_buckets)
        self.ranges = ranges                               # [(from|None, to|None, key)]

    def collect(self, seg, docs):
        vals, present = seg.dv_numeric(self.field)
        sel = present[docs]
        d, v = docs[sel], vals[docs][sel]
        out = {}
        for i, (lo, hi, _) in enumerate(self.ranges):
            m = np.ones(len(v), dtype=bool)
            if lo is not None:
                m &= v >= lo
            if hi is not None:
                m &= v < hi
            out[i] = self._bucket(int(m.sum()), d[m], seg)
        return out

    def finalize(self, p):
        out = []
        for i, (lo, hi, key) in enumerate(self.ranges):
            kf = {"key": key}
            for nm, bound in (("from", lo), ("to", hi)):
                if bound is not None:
                    kf[nm] = bound
                    if self.ftype == "date":
                        kf[nm + "_as_string"] = dates.format_millis(bound)
            out.append(self._render(kf, p.get(i) or self._empty_bucket()))
        return self._finish(out)


# ------------------------------------------------------------------- pipeline aggregations
# They post-process FINALIZED results (after shards/segments are merged), so they have nothing to collect
# or ship: collect/merge/wire are no-ops and the coordinator computes them exactly once.
_REF = re.compile(r"^([^.\[\]>]+)(?:\.([^.\[\]>]+)|\[([0-9.]+)\])?$")


def _parse_ref(text: str, kind: str) -> tuple:
    """'sales' | 'sales.avg' (stats) | 'load[99.0]' (percentiles) | '_count'  ->  (name, prop|None)."""
    m = _REF.match(text.strip()) if isinstance(text, str) else None
    if not m:
        raise ValueError(f"'{kind}.buckets_path' has an invalid metric reference {text!r}")
    prop = m.group(2)
    if m.group(3) is not None:
        try:
            prop = pct_key(float(m.group(3)))
        except ValueError:
            raise ValueError(f"'{kind}.buckets_path': bad percentile in {text!r}") from None
    return m.group(1), prop


def _check_ref(siblings: dict, ref: tuple, kind: str) -> None:
    name, prop = ref
    if name == "_count":
        if prop is not None:
            raise ValueError(f"'{kind}.buckets_path': _count has no properties")
        return
    a = siblings.get(name)
    if a is None or a.pipeline:
        raise ValueError(f"'{kind}.buckets_path' refers to '{name}', which is not a metric aggregation here")
    if isinstance(a, BucketAgg):
        raise ValueError(f"'{kind}.buckets_path': '{name}' is a bucket aggregation, name a metric inside it")
    if isinstance(a, NumericMetric) and a.typ == "stats":
        if prop not in ("count", "min", "max", "avg", "sum"):
            raise ValueError(f"'{kind}.buckets_path': '{name}' is a stats aggregation, use {name}.avg etc.")
    elif isinstance(a, Percentiles):
        if prop not in {pct_key(x) for x in a.percents}:
            raise ValueError(f"'{kind}.buckets_path': use {name}[<one of its percents>], e.g. {name}[99.0]")
    elif isinstance(a, PercentileRanks):
        if prop not in {pct_key(x) for x in a.values}:
            raise ValueError(f"'{kind}.buckets_path': use {name}[<one of its values>]")
    elif prop not in (None, "value"):
        raise ValueError(f"'{kind}.buckets_path': '{name}' is a single-value metric, drop '.{prop}'")


def _extract(bucket: dict, ref: tuple):
    name, prop = ref
    if name == "_count":
        return bucket["doc_count"]
    node = bucket.get(name)
    if node is None:
        return None
    if prop is None or prop == "value":
        return node.get("value")
    return node["values"].get(prop) if "values" in node else node.get(prop)


class Pipeline(Agg):
    pipeline = True

    def __init__(self, name, kind, path):
        super().__init__(name, {})
        self.typ, self.path = kind, path

    def empty(self):
        return None

    def collect(self, seg, docs):
        return None

    def merge(self, parts):
        return None

    def finalize(self, partial):
        raise AssertionError("pipeline aggregations are finalized through finalize_all()")

    def bind(self, siblings: dict, parent) -> None:
        raise NotImplementedError


class ParentPipeline(Pipeline):
    """cumulative_sum | derivative: add a value to every bucket of the enclosing (date_)histogram."""

    def bind(self, siblings, parent):
        if parent not in ("histogram", "date_histogram"):
            raise ValueError(f"'{self.typ}' must be inside a histogram or date_histogram aggregation")
        self.ref = _parse_ref(self.path, self.typ)
        _check_ref(siblings, self.ref, self.typ)

    def apply_parent(self, buckets: list) -> None:
        if self.typ == "cumulative_sum":
            running = 0.0
            for b in buckets:
                v = _extract(b, self.ref)
                if v is not None:
                    running += v
                b[self.name] = {"value": running}
        else:                                              # derivative; missing buckets are skipped (gap_policy: skip)
            prev = None
            for b in buckets:
                v = _extract(b, self.ref)
                if v is None:
                    continue
                if prev is not None:
                    b[self.name] = {"value": v - prev}
                prev = v


class SiblingPipeline(Pipeline):
    """sum/avg/min/max/stats_bucket: one number (or stats) over the buckets of a sibling bucket aggregation."""

    def bind(self, siblings, parent):
        parts = [x.strip() for x in self.path.split(">")] if isinstance(self.path, str) else []
        if len(parts) < 2 or not all(parts):
            raise ValueError(f"'{self.typ}.buckets_path' must look like 'bucket_agg>metric', got {self.path!r}")
        node = siblings.get(parts[0])
        if node is None or node.pipeline or not isinstance(node, BucketAgg):
            raise ValueError(f"'{self.typ}.buckets_path': '{parts[0]}' is not a bucket aggregation at this level")
        self.first, self.mids = parts[0], []
        for mid in parts[1:-1]:
            nxt = node.subs.get(mid)
            if not isinstance(nxt, BucketAgg):
                raise ValueError(f"'{self.typ}.buckets_path': '{mid}' is not a bucket aggregation")
            self.mids.append(mid)
            node = nxt
        self.ref = _parse_ref(parts[-1], self.typ)
        _check_ref(node.subs, self.ref, self.typ)

    def _gather(self, result: dict, mids: list) -> list:
        out = []
        for b in result["buckets"]:
            if mids:
                out.extend(self._gather(b[mids[0]], mids[1:]))
            else:
                out.append((b.get("key"), _extract(b, self.ref)))
        return out

    def finalize_sibling(self, results: dict) -> dict:
        pairs = [(k, v) for k, v in self._gather(results[self.first], self.mids) if v is not None]
        vals = [v for _, v in pairs]
        total = float(sum(vals))
        if self.typ == "sum_bucket":
            return {"value": total}
        if self.typ == "avg_bucket":
            return {"value": total / len(vals) if vals else None}
        if self.typ in ("min_bucket", "max_bucket"):
            if not vals:
                return {"value": None, "keys": []}
            best = (min if self.typ == "min_bucket" else max)(vals)
            return {"value": best, "keys": [k for k, v in pairs if v == best]}
        return {"count": len(vals), "min": min(vals) if vals else None, "max": max(vals) if vals else None,
                "avg": total / len(vals) if vals else None, "sum": total}


def finalize_all(plan: dict, merged: dict) -> dict:
    """Finalize a parsed plan from merged partials, then run sibling pipelines over the results."""
    out = {n: a.finalize(merged[n]) for n, a in plan.items() if not a.pipeline}
    for n, a in plan.items():
        if a.pipeline:
            out[n] = a.finalize_sibling(out)
    return {n: out[n] for n in plan}


# ------------------------------------------------------------------- parsing
def _positive(params, key, default, kind, integer=True):
    v = params.get(key, default)
    ok = isinstance(v, int) and not isinstance(v, bool) if integer else (
        isinstance(v, (int, float)) and not isinstance(v, bool))
    if not ok or not v > 0:
        raise ValueError(f"'{kind}.{key}' must be a positive {'integer' if integer else 'number'}")
    return v


def _min_doc_count(params, default, kind):
    v = params.get("min_doc_count", default)
    if not isinstance(v, int) or isinstance(v, bool) or v < default and kind == "terms" or v < 0:
        raise ValueError(f"'{kind}.min_doc_count' must be an integer >= {1 if kind == 'terms' else 0}")
    return v


def _build_metric(kind):
    def build(name, params, subs, schema, max_buckets):
        if kind == "cardinality":
            _check(params, ("field", "precision_threshold"), kind)
            f, typ = _field(params, kind, schema, ("int", "float", "date", "keyword"))
            return Cardinality(name, f, typ, _positive(params, "precision_threshold", 3000, kind))
        _check(params, ("field",), kind)
        if kind == "value_count":
            f, typ = _field(params, kind, schema, ("int", "float", "date", "keyword"))
            return ValueCount(name, f, typ)
        f, typ = _field(params, kind, schema, NUMERIC)
        return NumericMetric(name, kind, f, typ)
    return build


def _build_terms(name, params, subs, schema, max_buckets):
    _check(params, ("field", "size", "order", "min_doc_count"), "terms")
    f, typ = _field(params, "terms", schema, ("keyword", "int", "float", "date"))
    size = _positive(params, "size", 10, "terms")
    if size > max_buckets:
        raise ValueError(f"terms.size {size} exceeds max_buckets {max_buckets}")
    order = params.get("order", {"_count": "desc"})
    if not isinstance(order, dict) or len(order) != 1:
        raise ValueError("terms.order must be like {'_count': 'desc'}, {'_key': 'asc'} or {'<metric sub-agg>': 'desc'}")
    (by, direction), = order.items()
    if direction not in ("asc", "desc"):
        raise ValueError("terms.order direction must be 'asc' or 'desc'")
    if by not in ("_count", "_key"):
        if by not in subs or subs[by].typ not in SINGLE_VALUE:
            raise ValueError(f"terms.order '{by}' must name a single-value metric sub-aggregation")
    return Terms(name, f, typ, subs, max_buckets, size, (by, direction), _min_doc_count(params, 1, "terms"))


def _build_histogram(name, params, subs, schema, max_buckets):
    _check(params, ("field", "interval", "offset", "min_doc_count"), "histogram")
    f, typ = _field(params, "histogram", schema, ("int", "float"))
    interval = _positive(params, "interval", None, "histogram", integer=False) if "interval" in params else None
    if interval is None:
        raise ValueError("histogram needs an 'interval'")
    offset = params.get("offset", 0)
    if not isinstance(offset, (int, float)) or isinstance(offset, bool):
        raise ValueError("histogram.offset must be a number")
    return Histogram(name, f, typ, subs, max_buckets, interval, offset, _min_doc_count(params, 0, "histogram"))


def _build_date_histogram(name, params, subs, schema, max_buckets):
    _check(params, ("field", "calendar_interval", "fixed_interval", "min_doc_count"), "date_histogram")
    f, typ = _field(params, "date_histogram", schema, ("date",))
    cal, fixed = params.get("calendar_interval"), params.get("fixed_interval")
    if (cal is None) == (fixed is None):
        raise ValueError("date_histogram needs exactly one of calendar_interval or fixed_interval")
    if cal is not None and cal not in dates.CALENDAR_UNITS:
        raise ValueError(f"calendar_interval must be one of {dates.CALENDAR_UNITS}")
    return DateHistogram(name, f, typ, subs, max_buckets, cal,
                         dates.parse_fixed_interval(fixed) if fixed is not None else None,
                         _min_doc_count(params, 0, "date_histogram"))


def _build_range(name, params, subs, schema, max_buckets):
    _check(params, ("field", "ranges"), "range")
    f, typ = _field(params, "range", schema, NUMERIC)
    rs = params.get("ranges")
    if not isinstance(rs, list) or not rs:
        raise ValueError("range.ranges must be a non-empty list of {from, to, key}")
    out = []
    for r in rs:
        if not isinstance(r, dict) or set(r) - {"from", "to", "key"} or ("from" not in r and "to" not in r):
            raise ValueError("each range needs 'from' and/or 'to' (and optionally 'key')")
        conv = dates.parse_date if typ == "date" else (lambda v: v)
        lo = conv(r["from"]) if r.get("from") is not None else None
        hi = conv(r["to"]) if r.get("to") is not None else None
        for b in (lo, hi):
            if b is not None and (isinstance(b, bool) or not isinstance(b, (int, float))):
                raise ValueError("range bounds must be numbers" + (" or dates" if typ == "date" else ""))
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError("range 'from' must be less than 'to'")
        key = r.get("key") or f"{'*' if lo is None else lo}-{'*' if hi is None else hi}"
        out.append((lo, hi, key))
    return Range(name, f, typ, subs, max_buckets, out)


def _number_list(params, key, kind, lo=None, hi=None, default=None):
    v = params.get(key, default)
    if not isinstance(v, (list, tuple)) or not v or len(v) > 100:
        raise ValueError(f"'{kind}.{key}' must be a non-empty list of at most 100 numbers")
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or x != x or abs(x) == float("inf"):
            raise ValueError(f"'{kind}.{key}' must contain only finite numbers")
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            raise ValueError(f"'{kind}.{key}' values must be between {lo} and {hi}")
        out.append(float(x))
    return out


def _compression(params, kind):
    c = _positive(params, "compression", 100, kind, integer=False)
    if c > 10000:
        raise ValueError(f"'{kind}.compression' must be at most 10000")
    return float(c)


def _build_percentiles(name, params, subs, schema, max_buckets):
    _check(params, ("field", "percents", "compression"), "percentiles")
    f, typ = _field(params, "percentiles", schema, NUMERIC)
    return Percentiles(name, f, typ, _number_list(params, "percents", "percentiles", 0, 100, DEFAULT_PERCENTS),
                       _compression(params, "percentiles"))


def _build_percentile_ranks(name, params, subs, schema, max_buckets):
    _check(params, ("field", "values", "compression"), "percentile_ranks")
    f, typ = _field(params, "percentile_ranks", schema, NUMERIC)
    if "values" not in params:
        raise ValueError("percentile_ranks needs 'values'")
    return PercentileRanks(name, f, typ, _number_list(params, "values", "percentile_ranks"),
                           _compression(params, "percentile_ranks"))


def _build_pipeline(kind):
    cls = ParentPipeline if kind in PARENT_PIPELINES else SiblingPipeline

    def build(name, params, subs, schema, max_buckets):
        _check(params, ("buckets_path",), kind)
        path = params.get("buckets_path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"'{kind}' needs a 'buckets_path'")
        return cls(name, kind, path)
    return build


_BUILDERS = {
    **{k: _build_metric(k) for k in ("sum", "avg", "min", "max", "stats", "value_count", "cardinality")},
    "terms": _build_terms, "histogram": _build_histogram,
    "date_histogram": _build_date_histogram, "range": _build_range,
    "percentiles": _build_percentiles, "percentile_ranks": _build_percentile_ranks,
    **{k: _build_pipeline(k) for k in PARENT_PIPELINES + SIBLING_PIPELINES},
}
_METRICS = {"sum", "avg", "min", "max", "stats", "value_count", "cardinality", "percentiles", "percentile_ranks",
            *PARENT_PIPELINES, *SIBLING_PIPELINES}


def parse_aggs(spec, schema: dict, max_buckets: int = 65536, depth: int = 0, parent=None) -> dict[str, Agg]:
    """Validate a spec against the doc-values schema and build the aggregation tree."""
    if not isinstance(spec, dict) or not spec:
        raise ValueError("aggs must be a non-empty object")
    if depth >= MAX_DEPTH:
        raise ValueError(f"aggregations nested too deeply (max {MAX_DEPTH})")
    out = {}
    for name, body in spec.items():
        if not isinstance(name, str) or not name or name in RESERVED:
            raise ValueError(f"invalid aggregation name {name!r} (reserved: {', '.join(RESERVED)})")
        if not isinstance(body, dict):
            raise ValueError(f"aggregation '{name}' must be an object")
        sub_spec = body.get("aggs", body.get("aggregations"))
        kinds = [k for k in body if k not in ("aggs", "aggregations")]
        if len(kinds) != 1:
            raise ValueError(f"aggregation '{name}' must define exactly one type, got {kinds}")
        kind = kinds[0]
        if kind not in _BUILDERS:
            raise ValueError(f"unknown aggregation type '{kind}' (have: {', '.join(sorted(_BUILDERS))})")
        if sub_spec is not None and kind in _METRICS:
            raise ValueError(f"'{kind}' cannot have sub-aggregations")
        subs = parse_aggs(sub_spec, schema, max_buckets, depth + 1, kind) if sub_spec else {}
        out[name] = _BUILDERS[kind](name, body[kind], subs, schema, max_buckets)
    for a in out.values():                      # pipelines need their siblings, so bind once all exist
        if a.pipeline:
            a.bind(out, parent)
    return out
