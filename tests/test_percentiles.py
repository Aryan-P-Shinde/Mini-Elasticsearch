import json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from mini_es.analytics import parse_aggs
from mini_es.tdigest import TDigest
from test_analytics import SCENARIOS, SCHEMA, assert_same, make_docs, states
from test_cluster import loaded


def exact_q(values, q):
    """Independent reference for the digest's definition: ranks at i + 0.5, min/max as end points."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = len(v)
    xs = np.concatenate([[0.0], np.arange(n) + 0.5, [float(n)]])
    ys = np.concatenate([[v[0]], v, [v[-1]]])
    return float(np.interp(q * n, xs, ys))


# ------------------------------------------------------------------ the digest itself
def test_exact_while_small_and_order_independent():
    rng = np.random.default_rng(0)
    X = rng.normal(size=1500)
    d = TDigest(100)
    d.add_values(X)
    assert len(d) == 1500 and d.count == 1500                       # nothing compressed below the limit
    for q in (0, .001, .1, .5, .9, .999, 1):
        assert abs(d.quantile(q) - exact_q(X, q)) < 1e-12, q
    parts = np.array_split(X, 7)
    a, b = TDigest(100), TDigest(100)
    for p in parts:
        t = TDigest(100); t.add_values(p); a.merge_from(t)
    for p in reversed(parts):
        t = TDigest(100); t.add_values(p); b.merge_from(t)
    assert [a.quantile(q) for q in (.01, .5, .99)] == [b.quantile(q) for q in (.01, .5, .99)]
    assert a.min == X.min() and a.max == X.max()


def test_accuracy_after_compression_and_merging():
    rng = np.random.default_rng(1)
    for name, X in (("normal", rng.standard_normal(300_000)), ("lognormal", rng.lognormal(0, 1.5, 300_000)),
                    ("uniform", rng.random(300_000))):
        d = TDigest(100)
        for chunk in np.array_split(X, 40):
            t = TDigest(100); t.add_values(chunk); d.merge_from(t)
        assert d.count == len(X) and len(d) <= d.exact_limit, (name, len(d))
        S = np.sort(X)
        for q in (.001, .01, .05, .25, .5, .75, .95, .99, .999):
            rank = np.searchsorted(S, d.quantile(q)) / len(S)
            tol = 0.004 if .05 <= q <= .95 else 0.001                 # tails are the point of a t-digest
            assert abs(rank - q) < tol, (name, q, rank)
        assert d.quantile(0) == S[0] and d.quantile(1) == S[-1]


def test_rank_inverts_quantile_and_empty_digest():
    d = TDigest(100)
    assert d.quantile(.5) is None and d.rank(1.0) is None and d.count == 0
    d.add_values(np.arange(1, 1001, dtype=float))
    for x in (1, 10, 250, 500.5, 990, 1000):
        assert abs(d.quantile(d.rank(x)) - x) < 1.0, x
    assert d.rank(0) == 0.0 and d.rank(5000) == 1.0
    try:
        d.quantile(1.5); assert False
    except ValueError:
        pass


def test_wire_round_trip_is_exact():
    rng = np.random.default_rng(2)
    d = TDigest(50)
    d.add_values(rng.random(30_000))                                  # compressed
    back = TDigest.from_dict(json.loads(json.dumps(d.to_dict())))
    assert [back.quantile(q) for q in (0, .3, .99, 1)] == [d.quantile(q) for q in (0, .3, .99, 1)]
    e = TDigest.from_dict(json.loads(json.dumps(TDigest(10).to_dict())))
    assert e.count == 0 and e.quantile(.5) is None


# ------------------------------------------------------------------ percentiles aggregation
def test_percentiles_exact_on_every_engine_state():
    for state, es, live in states(make_docs()):
        for sname, kw, pred in SCENARIOS:
            sel = [x for x in live if pred(x)]
            prices = [d["price"] for d in sel if d.get("price") is not None]
            got = es.aggregate({"p": {"percentiles": {"field": "price", "percents": [0, 1, 25, 50, 99.9, 100]}},
                                "r": {"percentile_ranks": {"field": "price", "values": [50, 100, 150]}}}, **kw)
            if not prices:
                assert all(v is None for v in got["p"]["values"].values()), (state, sname)
                continue
            for pc in (0, 1, 25, 50, 99.9, 100):
                want = exact_q(prices, pc / 100.0)
                assert abs(got["p"]["values"][str(float(pc))] - want) < 1e-9, (state, sname, pc)
            S = np.sort(prices)
            xs = np.concatenate([[0.0], np.arange(len(S)) + 0.5, [float(len(S))]])
            ys = np.concatenate([[S[0]], S, [S[-1]]])
            for v in (50, 100, 150):
                want = 0.0 if v < S[0] else 100.0 if v >= S[-1] else float(np.interp(v, ys, xs)) / len(S) * 100
                assert abs(got["r"]["values"][str(float(v))] - want) < 1e-9, (state, sname, v)


def test_percentiles_default_percents_nested_and_int_date_fields():
    for state, es, live in states(make_docs()):
        out = es.aggregate({"by": {"terms": {"field": "brand", "size": 10},
                                   "aggs": {"p": {"percentiles": {"field": "qty", "percents": [50]}}}},
                           "d": {"percentiles": {"field": "created"}}})
        assert list(out["d"]["values"]) == ["1.0", "5.0", "25.0", "50.0", "75.0", "95.0", "99.0"], state
        assert out["d"]["values"]["1.0"] <= out["d"]["values"]["50.0"] <= out["d"]["values"]["99.0"]
        for b in out["by"]["buckets"]:
            q = [d["qty"] for d in live if d.get("brand") == b["key"] and d.get("qty") is not None]
            want = exact_q(q, .5) if q else None
            got = b["p"]["values"]["50.0"]
            assert (got is None and want is None) or abs(got - want) < 1e-9, (state, b["key"])


def test_percentiles_validation():
    bad = [{"p": {"percentiles": {"field": "price", "percents": [101]}}},
           {"p": {"percentiles": {"field": "price", "percents": []}}},
           {"p": {"percentiles": {"field": "price", "percents": ["a"]}}},
           {"p": {"percentiles": {"field": "price", "compression": 0}}},
           {"p": {"percentiles": {"field": "price", "compression": 10 ** 6}}},
           {"p": {"percentiles": {"field": "brand"}}},                 # keyword is not numeric
           {"p": {"percentiles": {"field": "price", "nope": 1}}},
           {"p": {"percentile_ranks": {"field": "price"}}},
           {"p": {"percentiles": {"field": "price"}, "aggs": {"x": {"sum": {"field": "price"}}}}}]
    for spec in bad:
        try:
            parse_aggs(spec, SCHEMA); assert False, spec
        except ValueError:
            pass


# ------------------------------------------------------------------ pipeline aggregations
def month_key(d):
    from mini_es.dates import parse_date
    return parse_date(d["created"])


def test_cumulative_sum_and_derivative_in_histogram():
    spec = {"h": {"histogram": {"field": "qty", "interval": 10, "min_doc_count": 0},
                  "aggs": {"tot": {"sum": {"field": "price"}},
                           "cum": {"cumulative_sum": {"buckets_path": "tot"}},
                           "cnt": {"cumulative_sum": {"buckets_path": "_count"}},
                           "der": {"derivative": {"buckets_path": "tot"}}}}}
    for state, es, live in states(make_docs()):
        out = es.aggregate(spec)["h"]["buckets"]
        run, run_n, prev = 0.0, 0, None
        for b in out:
            sel = [d for d in live if d.get("qty") is not None and int(d["qty"] // 10) * 10 == b["key"]]
            tot = sum(d["price"] for d in sel if d.get("price") is not None)
            run += tot; run_n += len(sel)
            assert abs(b["tot"]["value"] - tot) < 1e-6 and abs(b["cum"]["value"] - run) < 1e-6, (state, b["key"])
            assert b["cnt"]["value"] == run_n and b["doc_count"] == len(sel)
            if prev is None:
                assert "der" not in b, state                           # the first bucket has no derivative
            else:
                assert abs(b["der"]["value"] - (tot - prev)) < 1e-6, (state, b["key"])
            prev = tot


def test_date_histogram_pipelines_and_sibling_buckets():
    spec = {"m": {"date_histogram": {"field": "created", "calendar_interval": "month"},
                  "aggs": {"avg_price": {"avg": {"field": "price"}},
                           "s": {"stats": {"field": "qty"}},
                           "cum": {"cumulative_sum": {"buckets_path": "s.sum"}}}},
            "total": {"sum_bucket": {"buckets_path": "m>s.sum"}},
            "mean": {"avg_bucket": {"buckets_path": "m>avg_price"}},
            "lo": {"min_bucket": {"buckets_path": "m>avg_price"}},
            "hi": {"max_bucket": {"buckets_path": "m>avg_price"}},
            "st": {"stats_bucket": {"buckets_path": "m>_count"}}}
    for state, es, live in states(make_docs()):
        out = es.aggregate(spec)
        buckets = out["m"]["buckets"]
        sums = [b["s"]["sum"] for b in buckets]
        assert abs(out["total"]["value"] - sum(sums)) < 1e-6 and abs(buckets[-1]["cum"]["value"] - sum(sums)) < 1e-6
        avgs = [(b["key"], b["avg_price"]["value"]) for b in buckets if b["avg_price"]["value"] is not None]
        assert abs(out["mean"]["value"] - sum(v for _, v in avgs) / len(avgs)) < 1e-9
        assert out["lo"]["value"] == min(v for _, v in avgs) and out["hi"]["value"] == max(v for _, v in avgs)
        assert out["lo"]["keys"] == [k for k, v in avgs if v == out["lo"]["value"]]
        counts = [b["doc_count"] for b in buckets]
        assert out["st"] == {"count": len(counts), "min": min(counts), "max": max(counts),
                             "avg": sum(counts) / len(counts), "sum": float(sum(counts))}


def test_sibling_pipeline_over_terms_and_nested_path_and_percentile_ref():
    spec = {"by": {"terms": {"field": "brand", "size": 10},
                   "aggs": {"p": {"percentiles": {"field": "price", "percents": [50, 99]}},
                            "t": {"sum": {"field": "price"}}}},
            "best": {"max_bucket": {"buckets_path": "by>t"}},
            "med": {"avg_bucket": {"buckets_path": "by>p[50]"}},
            "p99": {"max_bucket": {"buckets_path": "by>p[99.0]"}},
            "nest": {"terms": {"field": "brand", "size": 10},
                     "aggs": {"inner": {"histogram": {"field": "qty", "interval": 25},
                                        "aggs": {"x": {"sum": {"field": "price"}}}}}},
            "deep": {"sum_bucket": {"buckets_path": "nest>inner>x"}},
            "empty": {"sum_bucket": {"buckets_path": "by>_count"}}}
    for state, es, live in states(make_docs()):
        out = es.aggregate(spec)
        by = {b["key"]: sum(d["price"] for d in live if d.get("brand") == b["key"] and d.get("price") is not None)
              for b in out["by"]["buckets"]}
        best = max(by.values())
        assert abs(out["best"]["value"] - best) < 1e-6 and out["best"]["keys"] == [k for k, v in by.items()
                                                                                  if abs(v - best) < 1e-9]
        meds = [b["p"]["values"]["50.0"] for b in out["by"]["buckets"] if b["p"]["values"]["50.0"] is not None]
        assert abs(out["med"]["value"] - sum(meds) / len(meds)) < 1e-9
        assert out["p99"]["value"] == max(b["p"]["values"]["99.0"] for b in out["by"]["buckets"]
                                          if b["p"]["values"]["99.0"] is not None)
        want_deep = sum(d["price"] for d in live if d.get("brand") is not None and d.get("qty") is not None
                        and d.get("price") is not None)
        assert abs(out["deep"]["value"] - want_deep) < 1e-6, state
        assert out["empty"]["value"] == sum(b["doc_count"] for b in out["by"]["buckets"])


def test_pipelines_on_empty_results():
    es = next(states(make_docs()))[1]
    out = es.aggregate({"m": {"date_histogram": {"field": "created", "calendar_interval": "month"},
                              "aggs": {"t": {"sum": {"field": "price"}}}},
                        "tot": {"sum_bucket": {"buckets_path": "m>t"}},
                        "hi": {"max_bucket": {"buckets_path": "m>t"}},
                        "st": {"stats_bucket": {"buckets_path": "m>t"}}},
                       query="nonexistentword")
    assert out["m"]["buckets"] == [] and out["tot"] == {"value": 0.0}
    assert out["hi"] == {"value": None, "keys": []}
    assert out["st"] == {"count": 0, "min": None, "max": None, "avg": None, "sum": 0.0}


def test_pipeline_validation():
    h = lambda **subs: {"h": {"histogram": {"field": "qty", "interval": 10}, "aggs": {"t": {"sum": {"field": "price"}},
                                                                                     "s": {"stats": {"field": "qty"}},
                                                                                     "p": {"percentiles": {"field": "price", "percents": [50]}},
                                                                                     **subs}}}
    bad = [{"c": {"cumulative_sum": {"buckets_path": "x"}}},                                   # no enclosing histogram
           {"t": {"terms": {"field": "brand"}, "aggs": {"c": {"cumulative_sum": {"buckets_path": "_count"}}}}},
           h(c={"cumulative_sum": {"buckets_path": "missing"}}),
           h(c={"cumulative_sum": {"buckets_path": "s"}}),                                     # stats needs .prop
           h(c={"cumulative_sum": {"buckets_path": "s.bogus"}}),
           h(c={"cumulative_sum": {"buckets_path": "t.avg"}}),                                 # single-value has no props
           h(c={"cumulative_sum": {"buckets_path": "p"}}),                                     # percentiles need [x]
           h(c={"cumulative_sum": {"buckets_path": "p[99]"}}),                                 # 99 is not requested
           h(c={"cumulative_sum": {"buckets_path": "_count.x"}}),
           h(c={"cumulative_sum": {"buckets_path": ""}}),
           h(c={"cumulative_sum": {}}),
           h(c={"cumulative_sum": {"buckets_path": "t", "extra": 1}}),
           h(c={"cumulative_sum": {"buckets_path": "t"}, "aggs": {"x": {"sum": {"field": "price"}}}}),
           {**h(), "x": {"sum_bucket": {"buckets_path": "h"}}},                                # needs bucket>metric
           {**h(), "x": {"sum_bucket": {"buckets_path": "nope>t"}}},
           {**h(), "x": {"sum_bucket": {"buckets_path": "h>nope"}}},
           {**h(), "x": {"sum_bucket": {"buckets_path": "h>t>z"}}},                            # t is not a bucket agg
           {**h(), "x": {"sum_bucket": {"buckets_path": "h>s"}}},
           {"t": {"sum": {"field": "price"}}, "x": {"sum_bucket": {"buckets_path": "t>_count"}}},
           {**h(), "x": {"sum_bucket": {"buckets_path": "h>t"}}, "y": {"sum_bucket": {"buckets_path": "x>t"}}}]
    for spec in bad:
        try:
            parse_aggs(spec, SCHEMA); assert False, spec
        except ValueError:
            pass
    ok = {**h(c={"cumulative_sum": {"buckets_path": "s.sum"}}, d={"derivative": {"buckets_path": "p[50.0]"}}),
          "x": {"avg_bucket": {"buckets_path": "h>t"}}}
    parse_aggs(ok, SCHEMA)
    try:                                           # terms may not order by a pipeline sub-aggregation
        parse_aggs({"t": {"terms": {"field": "brand", "order": {"c": "asc"}},
                          "aggs": {"c": {"sum_bucket": {"buckets_path": "x>y"}}}}}, SCHEMA); assert False
    except ValueError:
        pass


# ------------------------------------------------------------------ the cluster computes them identically
def test_cluster_percentiles_and_pipelines_equal_single_node():
    cluster, _, ref = loaded(4, 300)
    spec = {"m": {"date_histogram": {"field": "created", "calendar_interval": "month"},
                  "aggs": {"p": {"percentiles": {"field": "price", "percents": [5, 50, 95]}},
                           "t": {"sum": {"field": "price"}},
                           "cum": {"cumulative_sum": {"buckets_path": "t"}},
                           "der": {"derivative": {"buckets_path": "_count"}}}},
            "hi": {"max_bucket": {"buckets_path": "m>t"}},
            "tot": {"stats_bucket": {"buckets_path": "m>p[95.0]"}},
            "rk": {"percentile_ranks": {"field": "price", "values": [20, 100]}}}
    for _, kw, _ in SCENARIOS:
        assert_same(cluster.aggregate(spec, **kw), ref.aggregate(spec, **kw), str(kw))
    hits, aggs = cluster.search_with_aggs(spec, query="red", k=3)
    assert len(hits) == 3 and "hi" in aggs


def test_large_percentiles_merge_across_segments_within_error():
    from mini_es import MiniES, simple_analyzer
    rng = np.random.default_rng(5)
    vals = rng.lognormal(3, 1, 12_000)
    es = MiniES(analyzer=simple_analyzer(), doc_values={"price": "float"}, max_buffered_docs=500,
                merge_factor=99, cache_requests=0)
    for i, v in enumerate(vals):
        es.index({"id": i, "title": "w", "body": "b", "price": float(v)})
    spec = {"p": {"percentiles": {"field": "price", "percents": [1, 50, 99, 99.9]}}}
    before = es.aggregate(spec)["p"]["values"]
    es.force_merge()
    after = es.aggregate(spec)["p"]["values"]
    S = np.sort(vals)
    for pc in (1, 50, 99, 99.9):
        for got in (before[str(float(pc))], after[str(float(pc))]):
            rank = np.searchsorted(S, got) / len(S)
            q = pc / 100
            bound = np.pi / (2 * 100) * np.sqrt(q * (1 - q)) + 2e-4      # half a centroid's mass at that quantile
            assert abs(rank - q) < bound, (pc, rank, bound)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time(); fn(); print(f"ok {name} ({time.time()-t:.1f}s)")
