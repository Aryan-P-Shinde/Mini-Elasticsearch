"""HLL++ accuracy + aggregation latency.   python3 bench_analytics.py [n_docs]"""
import random, shutil, statistics, sys, tempfile, time
from datetime import datetime, timedelta, timezone
import numpy as np
from mini_es import MiniES, simple_analyzer
from mini_es.hll import HyperLogLogPlusPlus, hash_int64

print("== HyperLogLog++ accuracy (mean |error| over 8 random sets) ==")
print(f"{'threshold':>9s} {'p':>3s} {'registers':>9s} {'std err':>8s}   " + "".join(f"{n:>11,d}" for n in (1_000, 10_000, 100_000, 1_000_000)))
for thr in (100, 3000, 40_000):
    s0 = HyperLogLogPlusPlus(thr)
    row = []
    for n in (1_000, 10_000, 100_000, 1_000_000):
        errs = []
        for seed in range(8):
            rng = np.random.default_rng(seed * 7 + n)
            s = HyperLogLogPlusPlus(thr)
            s.add_hashes(hash_int64(rng.choice(2 ** 45, size=n, replace=False)))
            errs.append(abs(s.cardinality() - n) / n)
        row.append(f"{statistics.mean(errs) * 100:10.2f}%")
    print(f"{thr:>9d} {s0.p:>3d} {s0.m:>9,d} {1.04 / s0.m ** .5 * 100:7.2f}%   " + "".join(row))
a = HyperLogLogPlusPlus(); a.add_hashes(hash_int64(np.arange(0, 400_000)))
b = HyperLogLogPlusPlus(); b.add_hashes(hash_int64(np.arange(300_000, 700_000)))
t = time.perf_counter(); a.merge_from(b); ms = (time.perf_counter() - t) * 1000
print(f"\nmerge of two 400k-element sketches: {ms:.2f} ms -> {a.cardinality():,d} (true 700,000); sketch size {a.m} bytes\n")

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30_000
rng = random.Random(5)
BR = [f"brand{i}" for i in range(100)]
base = datetime(2024, 1, 1, tzinfo=timezone.utc)
docs = []
for i in range(N):
    docs.append({"id": i, "title": rng.choice(["red", "green", "blue"]) + " widget", "body": "gadget " + rng.choice(["fast", "slow"]),
                 "price": round(rng.uniform(1, 500), 2), "qty": rng.randint(0, 100), "brand": rng.choice(BR),
                 "user": f"user{rng.randrange(N * 2 // 3)}", "created": (base + timedelta(minutes=rng.randint(0, 60 * 24 * 730))).isoformat()})
d = tempfile.mkdtemp()
try:
    es = MiniES(analyzer=simple_analyzer(), path=d, max_buffered_docs=5000, merge_factor=99, cache_requests=0,
                doc_values={"price": "float", "qty": "int", "brand": "keyword", "user": "keyword", "created": "date"})
    t = time.time()
    for x in docs:
        es.index(x)
    es.commit()
    print(f"== aggregations over {N:,} docs in {len(es.segments)} on-disk segments (indexed in {time.time() - t:.0f}s) ==")
    true_users = len({x['user'] for x in docs})
    cases = [
        ("stats(price)", {"s": {"stats": {"field": "price"}}}, {}),
        ("terms(brand) top10", {"b": {"terms": {"field": "brand"}}}, {}),
        ("terms(brand) > avg(price) + max(qty)", {"b": {"terms": {"field": "brand", "size": 10, "order": {"a": "desc"}},
                                                  "aggs": {"a": {"avg": {"field": "price"}}, "m": {"max": {"field": "qty"}}}}}, {}),
        ("histogram(price, 25)", {"h": {"histogram": {"field": "price", "interval": 25}}}, {}),
        ("date_histogram(month)", {"d": {"date_histogram": {"field": "created", "calendar_interval": "month"}}}, {}),
        ("date_histogram(day) > avg(price)", {"d": {"date_histogram": {"field": "created", "calendar_interval": "day"},
                                                   "aggs": {"a": {"avg": {"field": "price"}}}}}, {}),
        ("cardinality(user)  [HLL++]", {"c": {"cardinality": {"field": "user"}}}, {}),
        ("terms(brand) > cardinality(user)", {"b": {"terms": {"field": "brand", "size": 5}, "aggs": {"c": {"cardinality": {"field": "user"}}}}}, {}),
        ("5 aggs at once", {"s": {"stats": {"field": "price"}}, "b": {"terms": {"field": "brand"}}, "h": {"histogram": {"field": "qty", "interval": 10}},
                            "d": {"date_histogram": {"field": "created", "calendar_interval": "quarter"}}, "c": {"cardinality": {"field": "user"}}}, {}),
        ("terms(brand) | text 'red' + price filter", {"b": {"terms": {"field": "brand"}}}, {"query": "red", "filters": {"price": {"lt": 100}}}),
    ]
    es.aggregate(cases[0][1])                                    # first call loads the doc-value columns
    print(f"{'aggregation':44s} {'ms (warm median)':>16s}")
    for label, spec, kw in cases:
        ts = []
        for _ in range(5):
            t = time.perf_counter(); out = es.aggregate(spec, **kw); ts.append((time.perf_counter() - t) * 1000)
        print(f"{label:44s} {statistics.median(ts):14.1f}ms")
    got = es.aggregate({"c": {"cardinality": {"field": "user"}}})["c"]["value"]
    t = time.perf_counter(); exact = len({x["user"] for x in docs}); py_ms = (time.perf_counter() - t) * 1000
    print(f"\ncardinality(user): HLL++ says {got:,d}, truth {true_users:,d} ({abs(got - true_users) / true_users * 100:.2f}% off); "
          f"a Python set over the raw docs takes {py_ms:.1f} ms and holds {exact:,d} strings, the sketch holds {HyperLogLogPlusPlus().m:,d} bytes")
finally:
    shutil.rmtree(d, ignore_errors=True)
