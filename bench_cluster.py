"""Single node vs real shard processes over HTTP.   python3 bench_cluster.py [n_docs] [n_shards]

NOTE: with ONE CPU core (check the first line) shard processes can't run in parallel, so this
measures the cluster's OVERHEAD (HTTP + JSON + extra round trips), not any parallel speedup."""
import os, random, shutil, statistics, sys, tempfile, time
from datetime import datetime, timedelta, timezone
import numpy as np
from mini_es.config import build_engine
from mini_es.launcher import LocalCluster

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12_000
S = int(sys.argv[2]) if len(sys.argv) > 2 else 3
print(f"cpu cores: {os.cpu_count()}   docs: {N:,}   shards: {S}\n")
env = {"MINI_ES_FIELDS": "title,body", "MINI_ES_BOOSTS": "title=2", "MINI_ES_BUFFER_DOCS": "2000",
       "MINI_ES_DOC_VALUES": "price=float,qty=int,brand=keyword,created=date", "MINI_ES_CACHE_REQUESTS": "0"}
rng = random.Random(3)
VOCAB = sorted({"".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(3, 9))) for _ in range(6000)})
rng.shuffle(VOCAB)
w = np.array([1.0 / (i + 1) for i in range(len(VOCAB))]); w /= w.sum()
nrng = np.random.default_rng(3)
base = datetime(2024, 1, 1, tzinfo=timezone.utc)
docs = [{"id": i, "title": " ".join(VOCAB[j] for j in nrng.choice(len(VOCAB), 5, p=w)),
         "body": " ".join(VOCAB[j] for j in nrng.choice(len(VOCAB), rng.randint(30, 60), p=w)),
         "price": round(rng.uniform(1, 500), 2), "qty": rng.randint(0, 100), "brand": f"brand{rng.randrange(50)}",
         "created": (base + timedelta(minutes=rng.randint(0, 60 * 24 * 365))).isoformat()} for i in range(N)]


def med(fn, reps=9):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


single = build_engine(env)
t = time.time()
for x in docs:
    single.index(x)
t_single = time.time() - t
d = tempfile.mkdtemp()
try:
    with LocalCluster(S, d, env) as lc:
        cl = lc.cluster()
        t = time.time()
        for i in range(0, N, 500):
            cl.index_many(docs[i:i + 500])
        t_cluster = time.time() - t
        print(f"bulk indexing:  single node {t_single:5.1f}s   cluster {t_cluster:5.1f}s  (500-doc batches over HTTP, JSON on the wire)")
        print(f"live docs: single {single.stats()['live_docs']:,}  cluster {cl.stats()['live_docs']:,}   per shard: "
              f"{[s['live_docs'] for s in cl.stats()['shards']]}\n")
        print(f"one empty round trip to a shard (HTTP + JSON floor): {med(lambda: cl._call(0, 'info'), 30):.2f} ms\n")
        c1, c2, rare = VOCAB[0], VOCAB[1], VOCAB[3000]
        cases = [("OR  2 common terms", f"{c1} {c2}", {}), ("OR  rare + common", f"{rare} {c1}", {}),
                 ("AND rare + common", f"{rare} {c1}", {"operator": "and"}), ("phrase", f'"{c1} {c2}"', {}),
                 ("OR  common + brand filter", f"{c1} {c2}", {"filters": {"brand": "brand7"}})]
        print(f"{'search, top 10 (median ms)':30s} {'single':>8s} {'cluster dfs':>12s} {'cluster qtf':>12s}")
        for label, q, kw in cases:
            a = med(lambda: single.search(q, k=10, **kw))
            b = med(lambda: cl.search(q, k=10, **kw))
            c = med(lambda: cl.search(q, k=10, search_type="query_then_fetch", **kw))
            print(f"{label:30s} {a:8.1f} {b:12.1f} {c:12.1f}")
        aggs = {"terms(brand)": {"b": {"terms": {"field": "brand", "size": 10}}},
                "date_histogram(month)+avg": {"d": {"date_histogram": {"field": "created", "calendar_interval": "month"}, "aggs": {"a": {"avg": {"field": "price"}}}}},
                "cardinality(brand)": {"c": {"cardinality": {"field": "brand"}}}}
        print(f"\n{'aggregation (median ms)':30s} {'single':>8s} {'cluster':>12s}")
        for label, spec in aggs.items():
            print(f"{label:30s} {med(lambda: single.aggregate(spec)):8.1f} {med(lambda: cl.aggregate(spec)):12.1f}")
        cl.close()
finally:
    shutil.rmtree(d, ignore_errors=True)
