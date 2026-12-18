"""WAND / skip lists / caches benchmark on the same Zipfian corpus as bench_storage.
   python3 bench_wand.py [n_docs]"""
import os, random, shutil, statistics, sys, tempfile, time
import numpy as np
from mini_es import MiniES, simple_analyzer
from mini_es.postings import COUNTERS

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12_000
rng = random.Random(7)
VOCAB = sorted({"".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(3, 10))) for _ in range(40_000)})
rng.shuffle(VOCAB)                                            # frequency rank != alphabetical order
w = np.array([1.0 / (i + 1) for i in range(len(VOCAB))]); w /= w.sum()
nrng = np.random.default_rng(7)


def doc(i):
    pick = lambda n: " ".join(VOCAB[j] for j in nrng.choice(len(VOCAB), size=n, p=w))
    return {"id": i, "title": pick(5), "body": pick(rng.randint(60, 100)), "price": round(rng.uniform(1, 500), 2)}


def median_ms(fn, reps=15, before=None):
    ts = []
    for _ in range(reps):
        if before:
            before()
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


d = tempfile.mkdtemp()
try:
    es = MiniES(analyzer=simple_analyzer(), path=d, max_buffered_docs=10 ** 9,
                doc_values={"price": "float"}, cache_requests=0)
    for i in range(N):
        es.index(doc(i))
    es.commit()
    seg = es.segments[0]
    common, mid, rare = VOCAB[:3], VOCAB[300:303], VOCAB[6000:6002]
    df = lambda t: seg.doc_freq("body", t)
    print(f"{N} docs, body df: common={[df(t) for t in common]} mid={[df(t) for t in mid]} rare={[df(t) for t in rare]}\n")

    cases = [
        ("OR  3 very common terms",        " ".join(common), {}),
        ("OR  1 rare + 2 common",          f"{rare[0]} {common[0]} {common[1]}", {}),
        ("OR  2 rare + 1 mid + 2 common",  f"{rare[0]} {rare[1]} {mid[0]} {common[0]} {common[1]}", {}),
        ("OR  5 mid-frequency terms",      " ".join(VOCAB[200:205]), {}),
        ("OR  1 rare + 2 common, k=100",   f"{rare[0]} {common[0]} {common[1]}", {"k": 100}),
        ("AND rare + common",              f"{rare[0]} {common[0]}", {"operator": "and"}),
        ("AND 3 mid-frequency terms",      " ".join(mid), {"operator": "and"}),
        ("AND 3 common",                   " ".join(common), {"operator": "and"}),
    ]

    def mode(name):
        if name == "exhaustive":
            es.use_wand = False
        elif name == "forced":
            es.use_wand, es.wand_min_postings_per_k, es.skip_min_postings = True, 0, 0
        else:
            es.use_wand, es.wand_min_postings_per_k, es.skip_min_postings = True, 500, 4000

    print("median ms, cold postings cache each run (so block decoding is included)\n")
    print(f"{'query':31s} {'exhaustive':>10s} {'forced':>8s} {'default':>8s}   {'docs scored: exh -> forced':>27s}  blocks")
    for label, q, kw in cases:
        kw = {"k": 10, **kw}
        ms = {}
        for m in ("exhaustive", "forced", "default"):
            mode(m)
            ms[m] = median_ms(lambda: es.search(q, **kw), reps=7, before=es.clear_caches)
        mode("forced"); COUNTERS.update(scored=0, blocks=0)
        es.clear_caches(); es.search(q, **kw)
        sc, bl = COUNTERS["scored"], COUNTERS["blocks"]
        fields = ("body", "title")
        sets = [{p.doc_id for p in seg.live_postings(f, t)} for t in q.split() for f in fields]
        exh = len(set().union(*sets)) if kw.get("operator") != "and" else "all matches"
        print(f"{label:31s} {ms['exhaustive']:8.1f}ms {ms['forced']:6.1f}ms {ms['default']:6.1f}ms   {str(exh):>12s} -> {sc:<9d}   {bl}")
    mode("default")

    print("\nCaches (query: OR 1 rare + 2 common, k=10):")
    q = f"{rare[0]} {common[0]} {common[1]}"
    mode("default")
    cold = median_ms(lambda: es.search(q), reps=9, before=es.clear_caches)
    warm = median_ms(lambda: es.search(q), reps=9)
    print(f"  postings-block cache  cold {cold:7.2f} ms -> warm {warm:7.2f} ms")
    es.cache_requests = 256
    es.search(q)
    hit = median_ms(lambda: es.search(q), reps=30)
    print(f"  request cache         miss {warm:7.2f} ms -> hit  {hit:7.3f} ms")
    f = {"price": {"lt": 100}}
    es.cache_requests = 0
    cold = median_ms(lambda: es.search(q, filters=f), reps=9, before=es.clear_caches)
    es.search(q, filters=f)
    warm = median_ms(lambda: es.search(q, filters=f), reps=9)
    print(f"  filter-mask cache     cold {cold:7.2f} ms -> warm {warm:7.2f} ms   (price<100 filter)")
    print("\nstats:", es.stats()["cache"])
finally:
    shutil.rmtree(d, ignore_errors=True)
