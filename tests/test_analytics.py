import math, os, random, shutil, sys, tempfile
from collections import Counter
from datetime import date, datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_es import MiniES, simple_analyzer
from mini_es.analytics import parse_aggs
from mini_es.dates import CALENDAR_UNITS, format_millis, parse_date

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MS = timedelta(milliseconds=1)
SCHEMA = {"price": "float", "qty": "int", "brand": "keyword", "created": "date"}
BRANDS = ["acme", "bolt", "cyan", "dyna", "echo"]
WORDS = ["red", "green", "blue", "fast", "slow", "big", "small"]


# ----------------------------------------------------------------- corpus + engine states
def make_docs(n=240, seed=3):
    rng = random.Random(seed)
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    docs = []
    for i in range(n):
        d = {"id": i, "title": "widget " + rng.choice(WORDS),
             "body": " ".join(rng.choices(WORDS, k=rng.randint(3, 12)))}
        if rng.random() > .1: d["price"] = round(rng.uniform(1, 200), 2)
        if rng.random() > .1: d["qty"] = rng.randint(0, 50)
        if rng.random() > .1: d["brand"] = rng.choice(BRANDS)
        if rng.random() > .1:
            t = base + timedelta(minutes=rng.randint(0, 60 * 24 * 500))
            d["created"] = t.isoformat().replace("+00:00", "Z") if rng.random() < .5 else (t - EPOCH) // MS
        docs.append(d)
    return docs


def build(docs, path=None, **kw):
    kw.setdefault("max_buffered_docs", 40)
    kw.setdefault("merge_factor", 99)
    es = MiniES(analyzer=simple_analyzer(), doc_values=kw.pop("doc_values", SCHEMA),
                cache_requests=0, path=path, **kw)
    for d in docs:
        es.index(d)
    return es


def mutate(es, truth):
    for i in range(0, 240, 9):                             # deletes (disk + memory segments)
        es.delete(i); truth.pop(i, None)
    for i in range(0, 240, 13):                            # updates move docs between buckets
        if i in truth:
            nd = {**truth[i], "price": 7.0, "brand": "zeta", "qty": 3, "created": "2026-02-02T02:02:02Z"}
            es.index(nd); truth[i] = nd


def states(docs):
    """Same logical data in four physical states."""
    truth = {d["id"]: d for d in docs}
    d = tempfile.mkdtemp()
    try:
        es = build(docs[:120], path=d); es.commit()
        for x in docs[120:]:
            es.index(x)
        mutate(es, truth)
        yield "mixed", es, list(truth.values())
        es.commit(); yield "committed", es, list(truth.values())
        es.force_merge(); yield "merged", es, list(truth.values())
        es.commit(); es.close()
        es2 = build([], path=d); yield "reopened", es2, list(truth.values()); es2.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ----------------------------------------------------------------- brute-force truth
def toks(d, f): return set(d.get(f, "").split())
def ms(d): return None if d.get("created") is None else parse_date(d["created"])
def text_match(d, words, op):
    if op == "or":
        return any(w in toks(d, f) for f in ("title", "body") for w in words)
    return any(all(w in toks(d, f) for w in words) for f in ("title", "body"))   # AND is per field


LO, HI = parse_date("2025-03-01"), parse_date("2025-09-01")
SCENARIOS = [
    ("all", {}, lambda d: True),
    ("text", {"query": "red"}, lambda d: text_match(d, ["red"], "or")),
    ("and", {"query": "red big", "operator": "and"}, lambda d: text_match(d, ["red", "big"], "and")),
    ("brand-filter", {"filters": {"brand": ["acme", "bolt"]}}, lambda d: d.get("brand") in ("acme", "bolt")),
    ("text+price", {"query": "blue", "filters": {"price": {"gte": 50, "lt": 150}}},
     lambda d: text_match(d, ["blue"], "or") and d.get("price") is not None and 50 <= d["price"] < 150),
    ("date-filter", {"filters": {"created": {"gte": "2025-03-01", "lt": "2025-09-01"}}},
     lambda d: ms(d) is not None and LO <= ms(d) < HI),
]


def assert_same(a, e, path=""):
    if isinstance(e, dict):
        assert isinstance(a, dict) and set(a) == set(e), (path, sorted(a) if isinstance(a, dict) else a, sorted(e))
        for k in e:
            assert_same(a[k], e[k], f"{path}/{k}")
    elif isinstance(e, list):
        assert isinstance(a, list) and len(a) == len(e), (path, len(a) if isinstance(a, list) else a, len(e))
        for i, (x, y) in enumerate(zip(a, e)):
            assert_same(x, y, f"{path}[{i}]")
    elif isinstance(e, float) or isinstance(a, float):
        assert a is not None and e is not None and abs(a - e) <= 1e-6 * max(1.0, abs(e)), (path, a, e)
    else:
        assert a == e, (path, a, e)


def run_battery(cases_fn, docs=None):
    for state, es, live in states(docs or make_docs()):
        for sname, kw, pred in SCENARIOS:
            sel = [x for x in live if pred(x)]
            for spec, expected in cases_fn(sel):
                assert_same(es.aggregate(spec, **kw), expected, f"{state}/{sname}")


def vals(sel, f):
    return [ms(d) if f == "created" else d[f] for d in sel if d.get(f) is not None]


# ----------------------------------------------------------------- metrics
def metric_cases(sel):
    spec, exp = {}, {}
    for f in ("price", "qty", "created"):
        v = vals(sel, f)
        n, s = len(v), float(sum(v))
        spec[f"sum_{f}"], exp[f"sum_{f}"] = {"sum": {"field": f}}, {"value": s}
        spec[f"avg_{f}"], exp[f"avg_{f}"] = {"avg": {"field": f}}, {"value": s / n if n else None}
        for kind, fn in (("min", min), ("max", max)):
            e = {"value": fn(v) if v else None}
            if f == "created" and v:
                e["value_as_string"] = format_millis(e["value"])
            spec[f"{kind}_{f}"], exp[f"{kind}_{f}"] = {kind: {"field": f}}, e
        spec[f"stats_{f}"] = {"stats": {"field": f}}
        exp[f"stats_{f}"] = {"count": n, "min": min(v) if v else None, "max": max(v) if v else None,
                             "avg": s / n if n else None, "sum": s}
        spec[f"vc_{f}"], exp[f"vc_{f}"] = {"value_count": {"field": f}}, {"value": n}
        spec[f"card_{f}"], exp[f"card_{f}"] = {"cardinality": {"field": f}}, {"value": len(set(v))}
    b = [d["brand"] for d in sel if d.get("brand") is not None]
    spec["vc_brand"], exp["vc_brand"] = {"value_count": {"field": "brand"}}, {"value": len(b)}
    spec["card_brand"], exp["card_brand"] = {"cardinality": {"field": "brand"}}, {"value": len(set(b))}
    return [(spec, exp)]


def test_metrics_match_truth_in_every_state():
    run_battery(metric_cases)


# ----------------------------------------------------------------- terms
def ranked(counter):
    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))


def terms_result(items, total, size):
    return {"doc_count_error_upper_bound": 0,
            "sum_other_doc_count": total - sum(n for _, n in items[:size]),
            "buckets": [{"key": k, "doc_count": n} for k, n in items[:size]]}


def avg_of(ds, f):
    v = [d[f] for d in ds if d.get(f) is not None]
    return sum(v) / len(v) if v else None


def terms_cases(sel):
    cases = []
    bc = Counter(d["brand"] for d in sel if d.get("brand") is not None)
    total = sum(bc.values())
    cases.append(({"b": {"terms": {"field": "brand"}}}, {"b": terms_result(ranked(bc), total, 10)}))
    cases.append(({"b": {"terms": {"field": "brand", "size": 3}}}, {"b": terms_result(ranked(bc), total, 3)}))
    cases.append(({"b": {"terms": {"field": "brand", "size": 4, "order": {"_key": "asc"}}}},
                  {"b": terms_result(sorted(bc.items()), total, 4)}))
    cases.append(({"b": {"terms": {"field": "brand", "size": 4, "order": {"_key": "desc"}}}},
                  {"b": terms_result(sorted(bc.items(), reverse=True), total, 4)}))
    kept = Counter({k: n for k, n in bc.items() if n >= 6})
    cases.append(({"b": {"terms": {"field": "brand", "min_doc_count": 6}}},
                  {"b": terms_result(ranked(kept), sum(kept.values()), 10)}))
    qc = Counter(d["qty"] for d in sel if d.get("qty") is not None)
    cases.append(({"q": {"terms": {"field": "qty", "size": 5}}}, {"q": terms_result(ranked(qc), sum(qc.values()), 5)}))
    groups = {}
    for d in sel:
        if d.get("brand") is not None:
            groups.setdefault(d["brand"], []).append(d)

    def bucket(k, ds):
        qs = Counter(d["qty"] for d in ds if d.get("qty") is not None)
        top = sorted(qs.items())[:2]
        qv = [d["qty"] for d in ds if d.get("qty") is not None]
        return {"key": k, "doc_count": len(ds), "avg_price": {"value": avg_of(ds, "price")},
                "q": {"doc_count_error_upper_bound": 0, "sum_other_doc_count": sum(qs.values()) - sum(n for _, n in top),
                      "buckets": [{"key": q, "doc_count": n,
                                   "mx": {"value": max((d["price"] for d in ds if d.get("qty") == q and d.get("price") is not None), default=None)}}
                                  for q, n in top]},
                "st": {"count": len(qv), "min": min(qv) if qv else None, "max": max(qv) if qv else None,
                       "avg": sum(qv) / len(qv) if qv else None, "sum": float(sum(qv))}}
    keyed = sorted(((avg_of(ds, "price"), k, ds) for k, ds in groups.items()), key=lambda x: x[1])
    have = sorted([x for x in keyed if x[0] is not None], key=lambda x: -x[0])      # stable: ties keep key order
    ordered = [(k, ds) for _, k, ds in have] + [(k, ds) for v, k, ds in keyed if v is None]
    top3 = ordered[:3]
    spec = {"b": {"terms": {"field": "brand", "size": 3, "order": {"avg_price": "desc"}},
                  "aggs": {"avg_price": {"avg": {"field": "price"}},
                           "q": {"terms": {"field": "qty", "size": 2, "order": {"_key": "asc"}},
                                 "aggs": {"mx": {"max": {"field": "price"}}}},
                           "st": {"stats": {"field": "qty"}}}}}
    cases.append((spec, {"b": {"doc_count_error_upper_bound": 0,
                               "sum_other_doc_count": total - sum(len(ds) for _, ds in top3),
                               "buckets": [bucket(k, ds) for k, ds in top3]}}))
    return cases


def test_terms_match_truth_in_every_state():
    run_battery(terms_cases)


# ----------------------------------------------------------------- histogram
def bucket_key(i, interval, offset):
    k = i * interval + offset
    return round(k, 12) if isinstance(k, float) else k


def hist_expected(sel, f, interval, offset, min_doc_count, with_avg=None):
    groups = {}
    for d in sel:
        if d.get(f) is not None:
            groups.setdefault(math.floor((float(d[f]) - offset) / interval), []).append(d)
    if not groups:
        return {"buckets": []}
    ids = range(min(groups), max(groups) + 1) if min_doc_count == 0 else sorted(groups)
    out = []
    for i in ids:
        ds = groups.get(i, [])
        if len(ds) >= min_doc_count:
            b = {"key": bucket_key(i, interval, offset), "doc_count": len(ds)}
            if with_avg:
                b["avg"] = {"value": avg_of(ds, with_avg)}
            out.append(b)
    return {"buckets": out}


def histogram_cases(sel):
    return [
        ({"h": {"histogram": {"field": "price", "interval": 25}, "aggs": {"avg": {"avg": {"field": "qty"}}}}},
         {"h": hist_expected(sel, "price", 25, 0, 0, with_avg="qty")}),
        ({"h": {"histogram": {"field": "qty", "interval": 7, "offset": 3, "min_doc_count": 2}}},
         {"h": hist_expected(sel, "qty", 7, 3, 2)}),
        ({"h": {"histogram": {"field": "price", "interval": 12.5, "min_doc_count": 1}}},
         {"h": hist_expected(sel, "price", 12.5, 0, 1)}),
    ]


def test_histogram_match_truth_in_every_state():
    run_battery(histogram_cases)


def test_histogram_gap_filling():
    es = build([{"id": i, "title": "x", "body": "y", "qty": q} for i, q in enumerate([2, 2, 9, 44, 45, -12])])
    got = es.aggregate({"h": {"histogram": {"field": "qty", "interval": 10}}})["h"]["buckets"]
    keys = [b["key"] for b in got]
    assert keys == list(range(-20, 50, 10))                                   # negatives, and empty buckets between
    assert {b["key"]: b["doc_count"] for b in got} == {-20: 1, -10: 0, 0: 3, 10: 0, 20: 0, 30: 0, 40: 2}
    got = es.aggregate({"h": {"histogram": {"field": "qty", "interval": 10, "min_doc_count": 1}}})["h"]["buckets"]
    assert [b["key"] for b in got] == [-20, 0, 40]


# ----------------------------------------------------------------- date histogram
def floor_ms(v, unit):
    dt = EPOCH + timedelta(milliseconds=v)
    z = dict(hour=0, minute=0, second=0, microsecond=0)
    if unit == "minute": dt = dt.replace(second=0, microsecond=0)
    elif unit == "hour": dt = dt.replace(minute=0, second=0, microsecond=0)
    elif unit == "day": dt = dt.replace(**z)
    elif unit == "week": dt = (dt - timedelta(days=dt.weekday())).replace(**z)
    elif unit == "month": dt = dt.replace(day=1, **z)
    elif unit == "quarter": dt = dt.replace(month=3 * ((dt.month - 1) // 3) + 1, day=1, **z)
    elif unit == "year": dt = dt.replace(month=1, day=1, **z)
    return (dt - EPOCH) // MS


def next_ms(k, unit):
    dt = EPOCH + timedelta(milliseconds=k)
    if unit == "minute": return k + 60_000
    if unit == "hour": return k + 3_600_000
    if unit == "day": return k + 86_400_000
    if unit == "week": return k + 7 * 86_400_000
    step = {"month": 1, "quarter": 3, "year": 12}[unit]
    y, m = divmod(dt.month - 1 + step, 12)
    return (dt.replace(year=dt.year + y, month=m + 1) - EPOCH) // MS


def date_expected(sel, unit=None, fixed=None, min_doc_count=0, with_avg=None):
    keyf = (lambda v: (v // fixed) * fixed) if fixed else (lambda v: floor_ms(v, unit))
    nxt = (lambda k: k + fixed) if fixed else (lambda k: next_ms(k, unit))
    groups = {}
    for d in sel:
        if ms(d) is not None:
            groups.setdefault(keyf(ms(d)), []).append(d)
    if not groups:
        return {"buckets": []}
    if min_doc_count == 0:
        keys, k = [], min(groups)
        while k <= max(groups):
            keys.append(k); k = nxt(k)
    else:
        keys = sorted(groups)
    out = []
    for k in keys:
        ds = groups.get(k, [])
        if len(ds) >= min_doc_count:
            b = {"key": k, "key_as_string": format_millis(k), "doc_count": len(ds)}
            if with_avg:
                b["avg"] = {"value": avg_of(ds, with_avg)}
            out.append(b)
    return {"buckets": out}


def date_cases(sel):
    cases = []
    for unit in ("week", "month", "quarter", "year"):
        cases.append(({"d": {"date_histogram": {"field": "created", "calendar_interval": unit},
                             "aggs": {"avg": {"avg": {"field": "price"}}}}},
                      {"d": date_expected(sel, unit, with_avg="price")}))
    cases.append(({"d": {"date_histogram": {"field": "created", "calendar_interval": "month", "min_doc_count": 3}}},
                  {"d": date_expected(sel, "month", min_doc_count=3)}))
    cases.append(({"d": {"date_histogram": {"field": "created", "fixed_interval": "30d"}}},
                  {"d": date_expected(sel, fixed=30 * 86_400_000)}))
    return cases


def test_date_histogram_match_truth_in_every_state():
    run_battery(date_cases)


def test_date_histogram_calendar_edges_and_pre_epoch():
    stamps = ["1960-06-15T10:00:00Z", "1969-12-31T23:59:59.999Z", "1970-01-01T00:00:00Z", "2024-02-29T12:00:00Z",
              "2024-12-31T23:59:59.999Z", "2025-01-01T00:00:00Z", "2025-03-02T23:59:59.999Z",   # Sunday night
              "2025-03-03T00:00:00Z", "2025-03-30T23:59:59Z", "2025-03-31T00:00:00Z",
              "2025-03-31T23:59:59.999Z", "2025-04-01T00:00:00Z", "2025-12-31T23:59:59.999Z", "2026-01-01T00:00:00Z"]
    docs = [{"id": i, "title": "x", "body": "y", "created": s} for i, s in enumerate(stamps)]
    es = build(docs, doc_values={"created": "date"})
    for unit in CALENDAR_UNITS:
        if unit in ("minute", "hour"):
            continue                                       # a 66-year span would be millions of buckets
        got = es.aggregate({"d": {"date_histogram": {"field": "created", "calendar_interval": unit,
                                                     "min_doc_count": 1}}})
        assert_same(got, {"d": date_expected(docs, unit, min_doc_count=1)}, unit)
    try:                                                   # ...and that guard really triggers
        es2 = build(docs, doc_values={"created": "date"}, max_buckets=1000)
        es2.aggregate({"d": {"date_histogram": {"field": "created", "calendar_interval": "hour"}}}); assert False
    except ValueError as e:
        assert "too many buckets" in str(e)
    assert format_millis(parse_date("1969-12-31T23:59:59.999Z")) == "1969-12-31T23:59:59.999Z"
    year_keys = [b["key_as_string"] for b in es.aggregate(
        {"d": {"date_histogram": {"field": "created", "calendar_interval": "year", "min_doc_count": 1}}})["d"]["buckets"]]
    assert year_keys[:3] == ["1960-01-01T00:00:00.000Z", "1969-01-01T00:00:00.000Z", "1970-01-01T00:00:00.000Z"]


def test_date_histogram_fine_grained_and_fixed():
    rng = random.Random(8)
    base = datetime(2025, 3, 1, tzinfo=timezone.utc)
    docs = [{"id": i, "title": "x", "body": "y",
             "created": (base + timedelta(seconds=rng.randint(0, 2 * 86_400))).isoformat()} for i in range(300)]
    es = build(docs, doc_values={"created": "date"}, max_buffered_docs=70)
    for unit in ("minute", "hour", "day"):
        got = es.aggregate({"d": {"date_histogram": {"field": "created", "calendar_interval": unit}}})
        assert_same(got, {"d": date_expected(docs, unit)}, unit)
    for fx, step in (("90m", 5_400_000), ("6h", 21_600_000), ("1d", 86_400_000), ("45s", 45_000), ("500ms", 500)):
        if fx in ("45s", "500ms"):
            continue                                       # would be too many buckets for a 2-day span
        got = es.aggregate({"d": {"date_histogram": {"field": "created", "fixed_interval": fx}}})
        assert_same(got, {"d": date_expected(docs, fixed=step)}, fx)


# ----------------------------------------------------------------- range
def range_cases(sel):
    pr = [(None, 50, "*-50"), (25, 100, "mid"), (100, None, "100-*")]
    spec = {"r": {"range": {"field": "price", "ranges": [{"to": 50}, {"from": 25, "to": 100, "key": "mid"}, {"from": 100}]},
                  "aggs": {"avg": {"avg": {"field": "qty"}}}}}
    buckets = []
    for lo, hi, key in pr:
        ds = [d for d in sel if d.get("price") is not None and (lo is None or d["price"] >= lo) and (hi is None or d["price"] < hi)]
        b = {"key": key, "doc_count": len(ds), "avg": {"value": avg_of(ds, "qty")}}
        if lo is not None: b["from"] = lo
        if hi is not None: b["to"] = hi
        buckets.append(b)
    cases = [(spec, {"r": {"buckets": buckets}})]
    a, b2 = parse_date("2025-03-01"), parse_date("2025-06-01")
    ds = [d for d in sel if ms(d) is not None and a <= ms(d) < b2]
    cases.append(({"r": {"range": {"field": "created", "ranges": [{"from": "2025-03-01", "to": "2025-06-01", "key": "spring"}]}}},
                  {"r": {"buckets": [{"key": "spring", "doc_count": len(ds), "from": a, "to": b2,
                                      "from_as_string": format_millis(a), "to_as_string": format_millis(b2)}]}}))
    return cases


def test_range_match_truth_in_every_state():
    run_battery(range_cases)


# ----------------------------------------------------------------- merge algebra
RICH = {
    "sum": {"sum": {"field": "price"}}, "avg": {"avg": {"field": "qty"}}, "st": {"stats": {"field": "price"}},
    "card": {"cardinality": {"field": "brand"}}, "vc": {"value_count": {"field": "created"}},
    "terms": {"terms": {"field": "brand", "size": 3},
              "aggs": {"a": {"avg": {"field": "price"}}, "c": {"cardinality": {"field": "qty"}},
                       "h": {"histogram": {"field": "price", "interval": 40}}}},
    "hist": {"histogram": {"field": "price", "interval": 20}, "aggs": {"t": {"terms": {"field": "brand"}}}},
    "dh": {"date_histogram": {"field": "created", "calendar_interval": "quarter"}, "aggs": {"m": {"max": {"field": "price"}}}},
    "rng": {"range": {"field": "qty", "ranges": [{"to": 10}, {"from": 5, "to": 40}, {"from": 40}]}, "aggs": {"c": {"cardinality": {"field": "brand"}}}},
}


def test_partials_merge_associatively_and_match_a_single_segment():
    es = build(make_docs(), max_buffered_docs=30)
    segs = es._searchable()
    assert len(segs) >= 6
    plan = parse_aggs(RICH, es.dv_schema)
    for name, agg in plan.items():
        parts = [agg.collect(s, es._matching_docs(s, False, [], [], "or", None)) for s in segs]
        whole = agg.finalize(agg.merge(parts))
        for label, other in (
                ("two halves", agg.merge([agg.merge(parts[:3]), agg.merge(parts[3:])])),
                ("reversed", agg.merge(list(reversed(parts)))),
                ("singletons", agg.merge([agg.merge([p]) for p in parts])),
                ("interleaved", agg.merge([agg.merge(parts[::2]), agg.merge(parts[1::2])]))):
            assert_same(agg.finalize(other), whole, f"{name}/{label}")
    before = es.aggregate(RICH)
    es.force_merge()
    assert len(es._searchable()) == 1
    assert_same(es.aggregate(RICH), before, "after force_merge")      # segment layout is invisible


# ----------------------------------------------------------------- cardinality (HLL++)
def test_cardinality_dense_mode_across_segments():
    n, distinct = 15_000, 9_000
    docs = [{"id": i, "title": "x", "body": "y", "user": f"u{i % distinct}", "n": i % distinct} for i in range(n)]
    es = build(docs, doc_values={"user": "keyword", "n": "int"}, max_buffered_docs=2500)
    assert len(es._searchable()) == 6
    for field in ("user", "n"):
        for thr, p in ((3000, 14), (500, 12)):
            got = es.aggregate({"c": {"cardinality": {"field": field, "precision_threshold": thr}}})["c"]["value"]
            sigma = 1.04 / math.sqrt(1 << p)
            assert abs(got - distinct) / distinct < 4 * sigma, (field, thr, got)     # dups across segments counted once
    small = es.aggregate({"c": {"cardinality": {"field": "user"}},
                          "f": {"cardinality": {"field": "user"}}}, query=None, filters={"n": {"lt": 1000}})
    assert small["c"]["value"] == 1000 == small["f"]["value"]                         # below threshold: exact


# ----------------------------------------------------------------- date doc-values type
def test_date_parsing_and_formatting():
    t = datetime(2025, 3, 4, 5, 6, 7, 250000, tzinfo=timezone.utc)
    want = (t - EPOCH) // MS
    ist = timezone(timedelta(hours=5, minutes=30))
    for v in ("2025-03-04T05:06:07.250Z", "2025-03-04T05:06:07.250+00:00", "2025-03-04 05:06:07.250",
              "2025-03-04T10:36:07.250+05:30", t, t.replace(tzinfo=None), t.astimezone(ist), want, float(want)):
        assert parse_date(v) == want, v
    assert parse_date("2025-03-04") == parse_date(date(2025, 3, 4)) == (datetime(2025, 3, 4, tzinfo=timezone.utc) - EPOCH) // MS
    assert parse_date("1969-12-31T23:59:59.999Z") == -1
    assert format_millis(want) == "2025-03-04T05:06:07.250Z"
    for bad in ("not a date", "2025-13-01", True, None, [1], float("nan")):
        try:
            parse_date(bad); assert False, bad
        except ValueError:
            pass


def test_date_field_indexing_filtering_sorting_and_validation():
    es = build([], max_buffered_docs=10)
    es.index({"id": 1, "title": "a", "body": "x", "created": "2025-03-01T00:00:00Z"})
    es.index({"id": 2, "title": "b", "body": "x", "created": "2024-01-01"})
    es.index({"id": 3, "title": "c", "body": "x", "created": 1_700_000_000_000})
    es.index({"id": 4, "title": "d", "body": "x"})                                   # missing date
    # doc3 = 2023-11-14 (epoch millis) < doc2 = 2024-01-01 < doc1 = 2025-03-01; doc4 has no date
    assert [h.id for h in es.search("x", sort=["created:asc"])] == [3, 2, 1, 4]       # missing last
    assert [h.id for h in es.search("x", sort=["created:desc"])] == [1, 2, 3, 4]
    assert {h.id for h in es.search("x", filters={"created": {"gte": "2023-12-01", "lt": 1_800_000_000_000}})} == {1, 2}
    assert {h.id for h in es.search("x", filters={"created": {"lt": "2024-01-01"}})} == {3}   # ISO string vs epoch-millis doc
    old = es.get(1)
    for bad in ("yesterday", "2025-02-30", True):
        try:
            es.index({"id": 1, "title": "a", "body": "x", "created": bad}); assert False, bad
        except ValueError as e:
            assert "created" in str(e)
    assert es.get(1) == old and es.stats()["live_docs"] == 4                         # rejected without side effects
    try:
        es.search("x", filters={"created": {"gte": "nonsense"}}); assert False
    except ValueError as e:
        assert "filter on 'created'" in str(e)
    mn = es.aggregate({"m": {"min": {"field": "created"}}})["m"]
    assert mn == {"value": 1_700_000_000_000, "value_as_string": "2023-11-14T22:13:20.000Z"}


# ----------------------------------------------------------------- degenerate inputs + validation
def test_empty_index_no_matches_and_missing_values():
    spec = {"s": {"sum": {"field": "price"}}, "a": {"avg": {"field": "price"}}, "mx": {"max": {"field": "created"}},
            "c": {"cardinality": {"field": "brand"}}, "vc": {"value_count": {"field": "qty"}},
            "t": {"terms": {"field": "brand"}}, "h": {"histogram": {"field": "price", "interval": 10}},
            "d": {"date_histogram": {"field": "created", "calendar_interval": "day"}},
            "r": {"range": {"field": "price", "ranges": [{"to": 5}]}}}
    nothing = {"s": {"value": 0.0}, "a": {"value": None}, "mx": {"value": None}, "c": {"value": 0}, "vc": {"value": 0},
               "t": {"doc_count_error_upper_bound": 0, "sum_other_doc_count": 0, "buckets": []},
               "h": {"buckets": []}, "d": {"buckets": []},
               "r": {"buckets": [{"key": "*-5", "doc_count": 0, "to": 5}]}}
    es = build([])
    assert_same(es.aggregate(spec), nothing)                                          # empty index
    es = build([{"id": 1, "title": "only text", "body": "no doc values here"}])
    assert_same(es.aggregate(spec), nothing)                                          # docs without any values
    assert_same(es.aggregate(spec, query="zzzunknown"), nothing)                      # query matches nothing
    es.index({"id": 2, "title": "t", "body": "b", "price": 3.0, "brand": "acme"})
    assert es.aggregate({"c": {"cardinality": {"field": "brand"}}, "n": {"value_count": {"field": "price"}}},
                        filters={"price": {"gt": 100}}) == {"c": {"value": 0}, "n": {"value": 0}}


def bad(es, spec, fragment, **kw):
    try:
        es.aggregate(spec, **kw)
    except ValueError as e:
        assert fragment in str(e), (fragment, str(e))
        return
    raise AssertionError(f"expected ValueError containing {fragment!r} for {spec}")


def test_validation_errors():
    es = build(make_docs(100), max_buckets=50)
    f = lambda **p: {"field": "price", **p}
    bad(es, {}, "non-empty")
    bad(es, {"a": {"nope": f()}}, "unknown aggregation type")
    bad(es, {"a": {"avg": {}}}, "needs a 'field'")
    bad(es, {"a": {"avg": {"field": "title"}}}, "not a doc-values field")
    bad(es, {"a": {"avg": {"field": "brand"}}}, "does not support keyword")
    bad(es, {"a": {"date_histogram": {"field": "price", "calendar_interval": "day"}}}, "does not support float")
    bad(es, {"a": {"histogram": {"field": "created", "interval": 5}}}, "does not support date")
    bad(es, {"a": {"avg": f(), "terms": {"field": "brand"}}}, "exactly one type")
    bad(es, {"a": {"avg": f(), "aggs": {"b": {"max": f()}}}}, "cannot have sub-aggregations")
    bad(es, {"key": {"avg": f()}}, "invalid aggregation name")
    bad(es, {"a": {"avg": f(extra=1)}}, "unknown parameter")
    bad(es, {"a": {"terms": {"field": "brand", "size": 0}}}, "positive integer")
    bad(es, {"a": {"terms": {"field": "brand", "size": 51}}}, "exceeds max_buckets")
    bad(es, {"a": {"terms": {"field": "brand", "order": {"nope": "desc"}}}}, "single-value metric")
    bad(es, {"a": {"terms": {"field": "brand", "order": {"s": "desc"}}, "aggs": {"s": {"stats": f()}}}}, "single-value metric")
    bad(es, {"a": {"terms": {"field": "brand", "order": {"_count": "sideways"}}}}, "asc")
    bad(es, {"a": {"terms": {"field": "brand", "min_doc_count": 0}}}, "min_doc_count")
    bad(es, {"a": {"histogram": f()}}, "needs an 'interval'")
    bad(es, {"a": {"histogram": f(interval=-5)}}, "positive")
    bad(es, {"a": {"date_histogram": {"field": "created"}}}, "exactly one of")
    bad(es, {"a": {"date_histogram": {"field": "created", "calendar_interval": "day", "fixed_interval": "1d"}}}, "exactly one of")
    bad(es, {"a": {"date_histogram": {"field": "created", "calendar_interval": "fortnight"}}}, "calendar_interval must be")
    bad(es, {"a": {"date_histogram": {"field": "created", "fixed_interval": "5x"}}}, "fixed_interval must look like")
    bad(es, {"a": {"range": f(ranges=[])}}, "non-empty list")
    bad(es, {"a": {"range": f(ranges=[{"from": 5, "to": 5}])}}, "less than")
    bad(es, {"a": {"range": f(ranges=[{"from": "abc"}])}}, "numbers")
    bad(es, {"a": {"range": f(ranges=[{"key": "x"}])}}, "'from' and/or 'to'")
    deep = {"leaf": {"avg": f()}}
    for i in range(5):
        deep = {f"l{i}": {"terms": {"field": "brand"}, "aggs": deep}}
    bad(es, deep, "nested too deeply")
    bad(es, {"a": {"histogram": f(interval=0.001)}}, "too many buckets")               # gap-fill explosion guard
    n_distinct = len({d["price"] for d in make_docs(100) if d.get("price") is not None})
    assert n_distinct > 50                                                               # (~90 distinct prices)
    bad(es, {"a": {"terms": {"field": "price"}}}, "too many buckets")
    try:
        es.search_with_aggs({"a": {"avg": f()}}, query="red", vector=[0.0]); assert False
    except ValueError as e:
        assert "vector" in str(e)
    bad(es, {"a": {"avg": f()}}, "expected a number", filters={"price": {"gte": "abc"}})
    try:
        es.aggregate({"a": {"avg": f()}}, filters={"nope": 1}); assert False
    except ValueError as e:
        assert "declare it in doc_values" in str(e)


def test_keyword_hash_cache_only_on_sealed_segments():
    docs = [{"id": i, "title": "x", "body": "y", "user": f"u{i % 37}"} for i in range(100)]
    es = build(docs, doc_values={"user": "keyword"}, max_buffered_docs=40)         # 2 sealed + 20 in the buffer
    spec = {"c": {"cardinality": {"field": "user"}}}
    assert es.aggregate(spec)["c"]["value"] == 37
    sealed = [s for s in es._searchable() if s.sealed]
    assert len(sealed) == 2 and all(list(s._hash_cache) == ["user"] for s in sealed)
    assert es._buffer._hash_cache == {}                                           # buffer still changes: never cached
    es.index({"id": 1000, "title": "x", "body": "y", "user": "brand-new"})        # new term lands in the buffer
    assert es.aggregate(spec)["c"]["value"] == 38
    es.clear_caches()
    assert all(s._hash_cache == {} for s in sealed)
    assert es.aggregate(spec)["c"]["value"] == 38
    # a sealed segment's hashes line up with its ordinals
    terms, _ = sealed[0].dv_keyword("user")
    from mini_es.hll import hash_str
    assert sealed[0].keyword_hashes("user").tolist() == [hash_str(t) for t in terms]


def test_search_with_aggs_hits_and_aggs_agree():
    docs = make_docs(120)
    es = build(docs)
    hits, aggs = es.search_with_aggs({"t": {"terms": {"field": "brand"}}}, query="red", k=3)
    assert len(hits) == 3
    total_in_agg = sum(b["doc_count"] for b in aggs["t"]["buckets"])
    expect = sum(1 for d in docs if text_match(d, ["red"], "or") and d.get("brand") is not None)
    assert total_in_agg == expect > 3                                    # aggs see ALL matches, not just the top 3
    hits, aggs = es.search_with_aggs({"c": {"value_count": {"field": "brand"}}}, k=0)
    assert hits == [] and aggs["c"]["value"] == sum(1 for d in docs if d.get("brand"))
    hits, aggs = es.search_with_aggs({"c": {"value_count": {"field": "brand"}}}, k=5)
    assert len(hits) == 5                                                # no query: match-all hits


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
