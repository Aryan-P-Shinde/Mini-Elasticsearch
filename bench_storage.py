"""Storage + term-dictionary benchmark on a Zipfian synthetic corpus.
   python3 bench_storage.py [n_docs]"""
import json, os, random, shutil, statistics, sys, tempfile, time
import numpy as np
from mini_es import MiniES, simple_analyzer
from mini_es.terms import fuzzy_terms

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12_000
rng = random.Random(7)
VOCAB = sorted({"".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(3, 10))) for _ in range(40_000)})
w = np.array([1.0 / (i + 1) for i in range(len(VOCAB))]); w /= w.sum()
nrng = np.random.default_rng(7)


def doc(i):
    body = " ".join(VOCAB[j] for j in nrng.choice(len(VOCAB), size=rng.randint(60, 100), p=w))
    title = " ".join(VOCAB[j] for j in nrng.choice(len(VOCAB), size=5, p=w))
    return {"id": i, "title": title, "body": body, "price": round(rng.uniform(1, 500), 2)}


def lev_le(a, b, d):
    if abs(len(a) - len(b)) > d:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] <= d


def timeit(fn, reps=20):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


d = tempfile.mkdtemp()
try:
    es = MiniES(analyzer=simple_analyzer(), path=d, max_buffered_docs=10 ** 9, doc_values={"price": "float"})
    t = time.time()
    for i in range(N):
        es.index(doc(i))
    print(f"indexed {N} docs in {time.time()-t:.1f}s")

    # what the previous JSON layout would have stored for the same data
    seg = es._buffer
    old = 0
    for f in seg.fields:
        ix = seg.indexes[f]
        old += len(json.dumps({t: [[p.doc_id, p.freq, p.positions] for p in pl] for t, pl in ix.postings.items()}))
        old += len(json.dumps(ix.doc_lens))
    old += len(json.dumps(seg.sources)) + len(json.dumps(seg.ext_ids))
    t = time.time(); es.commit(); print(f"commit (write binary segment): {time.time()-t:.1f}s")

    meta = es.segments[0].disk.meta
    sizes = dict(meta["sizes"])
    total = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.startswith("seg_"))
    print("\nOn-disk bytes by component:")
    for k, v in sizes.items():
        print(f"  {k:6s} {v/1e6:8.2f} MB")
    n_terms = {f: meta["terms"][f]["n_terms"] for f in seg.fields}
    print(f"  total  {total/1e6:8.2f} MB   vs old JSON layout {old/1e6:.2f} MB  ->  {old/total:.1f}x smaller")
    print(f"  terms: {n_terms}; docs: {N}")
    es.close()

    t = time.time(); es = MiniES(analyzer=simple_analyzer(), path=d, doc_values={"price": "float"})
    print(f"\nreopen (mmap, nothing decoded yet): {(time.time()-t)*1000:.0f} ms")
    s = es.segments[0]
    terms = [x for x, _ in s.term_dict("body").seek("")]
    common = VOCAB[:3]; mid = VOCAB[2000:2003]
    pre = terms[len(terms) // 2][:3]
    print(f"\nQuery latency (median ms, {len(terms)} body terms):")
    print(f"  OR  3 common terms      {timeit(lambda: es.search(' '.join(common), k=10)):8.2f}")
    print(f"  AND 3 mid terms         {timeit(lambda: es.search(' '.join(mid), k=10, operator='and')):8.2f}")
    print(f"  phrase (2 common)       {timeit(lambda: es.search('\"%s %s\"' % tuple(common[:2]))):8.2f}")
    print(f"  prefix  '{pre}*'          {timeit(lambda: es.search(pre + '*')):8.2f}")
    print(f"  wildcard 'a?c*e'        {timeit(lambda: es.search('a?c*e')):8.2f}")
    q = terms[len(terms) // 3]
    td = s.term_dict("body")
    for dist in (1, 2):
        fast = timeit(lambda: fuzzy_terms(td, q, dist, limit=10 ** 6), reps=5)
        naive = timeit(lambda: [x for x in terms if lev_le(q, x, dist)], reps=3)
        a = {x for x, _ in fuzzy_terms(td, q, dist, limit=10 ** 6)}
        assert a == {x for x in terms if lev_le(q, x, dist)}
        print(f"  fuzzy '{q}'~{dist}: seek+skip {fast:8.2f} ms  vs scan-every-term {naive:8.2f} ms  ({naive/fast:.1f}x)  [{len(a)} matches]")
    print(f"  price filter + text     {timeit(lambda: es.search(' '.join(common), k=10, filters={'price': {'lt': 50}})):8.2f}")
    print(f"  sort by price (OR)      {timeit(lambda: es.search(' '.join(common), k=10, sort=['price:asc'])):8.2f}")
finally:
    shutil.rmtree(d, ignore_errors=True)
