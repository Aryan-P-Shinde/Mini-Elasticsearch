import json, os, random, shutil, sys, tempfile
from bisect import bisect_left
from contextlib import contextmanager
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_es import MiniES, Analyzer, simple_analyzer
from mini_es import postings as pst
from mini_es.analyzer import (HtmlStripCharFilter, LowercaseFilter, StandardTokenizer, SynonymFilter)
from mini_es.postings import COUNTERS, NO_MORE, PostingsCursor

VOCAB = [f"w{i}" for i in range(80)]
WEIGHTS = [1 / (i + 1) for i in range(len(VOCAB))]       # Zipf: w0 is everywhere, w79 is rare


@contextmanager
def pblock(n):
    old = pst.PBLOCK
    pst.PBLOCK = n
    try:
        yield
    finally:
        pst.PBLOCK = old


def with_blocks(n):
    def deco(fn):
        def wrapper():
            with pblock(n):
                fn()
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


def corpus(n, seed=0):
    rng = random.Random(seed)
    docs = []
    for i in range(n):
        d = {"id": i,
             "title": " ".join(rng.choices(VOCAB, WEIGHTS, k=rng.randint(1, 4))),
             "body": " ".join(rng.choices(VOCAB, WEIGHTS, k=rng.randint(5, 40))),
             "brand": rng.choice("abc")}
        if rng.random() > 0.1:
            d["price"] = float(rng.randint(1, 100))
        docs.append(d)
    return docs


def engine(docs, path=None, **kw):
    kw.setdefault("max_buffered_docs", 70)
    kw.setdefault("merge_factor", 99)
    kw.setdefault("cache_requests", 0)
    kw.setdefault("wand_min_postings_per_k", 0)          # force the fast paths: that's what we test
    kw.setdefault("skip_min_postings", 0)
    es = MiniES(analyzer=kw.pop("analyzer", simple_analyzer()), boosts={"title": 2.0}, path=path,
                doc_values={"price": "float", "brand": "keyword"}, **kw)
    for d in docs:
        es.index(d)
    return es


def same_topk(a, b, ctx=""):
    """Equal scores rank-for-rank; ids equal except among ties at the cutoff."""
    sa, sb = [h.score for h in a], [h.score for h in b]
    assert len(sa) == len(sb) and all(abs(x - y) < 1e-9 for x, y in zip(sa, sb)), (ctx, sa, sb)
    if sa:
        cut = sa[-1] + 1e-9
        assert {h.id for h in a if h.score > cut} == {h.id for h in b if h.score > cut}, ctx


def both(es, *a, **kw):
    es.use_wand = True
    fast = es.search(*a, **kw)
    es.use_wand = False
    slow = es.search(*a, **kw)
    es.use_wand = True
    return fast, slow


def tmp(fn):
    def wrapper():
        d = tempfile.mkdtemp()
        try:
            fn(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    wrapper.__name__ = fn.__name__
    return wrapper


@with_blocks(8)
@tmp
def test_cursor_matches_postings_memory_and_disk(d):
    docs = corpus(300)
    mem = engine(docs, max_buffered_docs=10_000)
    disk = engine(docs, path=d, max_buffered_docs=10_000)
    disk.commit()
    rng = random.Random(4)
    for seg in (mem._buffer, disk.segments[0]):
        assert (seg.disk is not None) == (seg is disk.segments[0])
        for f in ("title", "body"):
            for t in VOCAB[:6] + rng.sample(VOCAB[6:], 6):
                truth = [(p.doc_id, p.freq) for p in seg.live_postings(f, t)]
                tp = seg.postings_view(f, t)
                if not truth:
                    assert tp is None
                    continue
                assert tp.df == len(truth) and tp.n_blocks == -(-len(truth) // 8)
                cur, got = PostingsCursor(tp), []
                while cur.advance(cur.doc + 1) < NO_MORE:
                    got.append((cur.doc, cur.freq))
                assert got == truth
                norms = seg.norms(f)
                for i in range(tp.n_blocks):                      # per-block skip data is exact
                    chunk = truth[i * 8:(i + 1) * 8]
                    assert tp.last[i] == chunk[-1][0]
                    assert tp.maxf[i] == max(fq for _, fq in chunk)
                    assert tp.mindl[i] == min(norms[dc] for dc, _ in chunk)
                docs_only = [dc for dc, _ in truth]               # random monotone skips
                cur = PostingsCursor(seg.postings_view(f, t))
                target = 0
                for _ in range(15):
                    target += rng.randint(0, 40)
                    i = bisect_left(docs_only, target)
                    want = docs_only[i] if i < len(docs_only) else NO_MORE
                    assert cur.advance(target) == want
                    if want == NO_MORE:
                        break
                    sh = PostingsCursor(seg.postings_view(f, t)).shallow(target)
                    assert sh[0] >= want                          # shallow block really holds `want`


@with_blocks(8)
@tmp
def test_wand_equals_exhaustive(d):
    docs = corpus(500)
    es = engine(docs[:300], path=d)
    es.commit()
    for doc in docs[300:]:
        es.index(doc)                                     # mix: committed (disk) + sealed + buffer
    for i in range(0, 500, 7):
        es.delete(i)                                      # tombstones in disk AND memory segments
    assert any(s.disk for s in es.segments) and any(not s.disk for s in es.segments)
    rng = random.Random(11)
    filters = [None, {"brand": "a"}, {"price": {"gte": 30}}, {"brand": ["b", "c"], "price": {"lt": 60}}]
    for n in range(70):
        q = " ".join(rng.choices(VOCAB, WEIGHTS, k=rng.randint(1, 5)))
        if n % 9 == 0:
            q += " zzzunknown"
        for k in (1, 3, 10, 40):
            f = filters[(n + k) % len(filters)]
            fast, slow = both(es, q, k=k, filters=f)
            same_topk(fast, slow, (q, k, f))
    fast, slow = both(es, "w0 w1", k=1000)                # k > number of matches
    same_topk(fast, slow)
    assert len(fast) == len(slow) > 100


@with_blocks(8)
def test_wand_groups_synonyms_prefix_fuzzy():
    an = Analyzer([HtmlStripCharFilter()], StandardTokenizer(),
                  [LowercaseFilter(), SynonymFilter(["w1, w2, w3", "w5 => w6, w7"])])
    es = engine(corpus(400), search_analyzer=an)
    for q in ("w1", "w5 w9", "w1*", "w7~1", "w3 w1* w60", "w2 w5 w8*", "w4~1 w20"):
        for op in ("or", "and"):
            for k in (3, 20):
                fast, slow = both(es, q, k=k, operator=op)
                same_topk(fast, slow, (q, op, k))
    assert both(es, "w1", k=5)[0]                         # synonyms really matched something


@with_blocks(8)
@tmp
def test_and_leapfrog_equals_exhaustive(d):
    es = engine(corpus(500), path=d)
    es.commit()
    for i in range(0, 500, 5):
        es.delete(i)
    rng = random.Random(2)
    for n in range(40):
        q = " ".join(rng.choices(VOCAB[:30], WEIGHTS[:30], k=rng.randint(2, 4)))
        for kw in ({}, {"filters": {"brand": "a"}}, {"sort": ["price:asc", "_score"]},
                   {"filters": {"price": {"gte": 20}}, "sort": ["price:desc"]}):
            fast, slow = both(es, q, k=500, operator="and", **kw)
            assert {h.id: round(h.score, 8) for h in fast} == {h.id: round(h.score, 8) for h in slow}, (q, kw)
            if "sort" in kw:
                assert [h.id for h in fast][:20] == [h.id for h in slow][:20] or \
                       [h.parts["sort"] for h in fast] == [h.parts["sort"] for h in slow]
    fast, slow = both(es, "w1 zzzunknown", k=10, operator="and")
    assert fast == slow == []
    fast, slow = both(es, "the", k=10, operator="and")    # (simple analyzer keeps 'the'; unknown -> none)
    assert fast == slow


@with_blocks(16)
def test_wand_and_leapfrog_actually_skip_work():
    rng = random.Random(5)
    es = MiniES(analyzer=simple_analyzer(), max_buffered_docs=10_000, cache_requests=0,
                skip_min_postings=0)          # (OR keeps the default gate: these lists are long)
    n = 3000
    for i in range(n):
        body = "alpha beta " + " ".join(rng.choices(VOCAB, WEIGHTS, k=rng.randint(3, 12)))
        if i % 250 == 7:
            body += " zeta"
        es.index({"id": i, "title": "t", "body": body})
    es.force_merge()
    seg = es.segments[0] if es.segments else es._buffer
    total_blocks = sum(seg.postings_view("body", t).n_blocks for t in ("alpha", "beta", "zeta"))
    union = len({p.doc_id for t in ("alpha", "beta", "zeta") for p in seg.live_postings("body", t)})

    COUNTERS.update(scored=0, blocks=0)
    fast, slow = both(es, "zeta alpha beta", k=3)
    same_topk(fast, slow)
    COUNTERS.update(scored=0, blocks=0)
    es.use_wand = True
    es.search("zeta alpha beta", k=3)
    # WAND walks docs in id order, so it must score docs until the heap holds k strong ones:
    # here the 3rd 'zeta' doc is id 507. After that only the remaining 'zeta' docs can beat theta,
    # so scored <= 507 + 9 (a principled bound), vs `union` = 3000 for exhaustive scoring.
    assert COUNTERS["scored"] <= 520 and COUNTERS["scored"] < 0.2 * union, (COUNTERS, union)
    assert COUNTERS["blocks"] < total_blocks / 3, (COUNTERS, total_blocks)

    COUNTERS.update(scored=0, blocks=0)
    res = es.search("zeta alpha", k=50, operator="and")               # rare AND ubiquitous
    assert len(res) == 12 and COUNTERS["blocks"] < total_blocks / 3, COUNTERS


def test_cost_gates_pick_the_cheaper_path():
    docs = corpus(300)
    small = engine(docs, wand_min_postings_per_k=500, skip_min_postings=4000, max_buffered_docs=10_000)
    forced = engine(docs, max_buffered_docs=10_000)
    for kw in ({}, {"operator": "and"}):
        COUNTERS.update(scored=0, blocks=0)
        a = small.search("w0 w1 w2", k=5, **kw)
        assert COUNTERS["scored"] == 0 and COUNTERS["blocks"] == 0       # short lists -> exhaustive
        b = forced.search("w0 w1 w2", k=5, **kw)
        assert COUNTERS["scored"] > 0                                     # forced -> cursors used
        same_topk(a, b, kw)
    big = engine(corpus(1200), wand_min_postings_per_k=100, max_buffered_docs=10_000)
    COUNTERS.update(scored=0, blocks=0)
    big.search("w0 w1 w2", k=5)                                           # ~ thousands of postings vs 5*100
    assert COUNTERS["scored"] > 0
    COUNTERS.update(scored=0, blocks=0)
    big.search("w0 w1 w2", k=500)                                         # k raises the bar -> exhaustive
    assert COUNTERS["scored"] == 0


def test_request_cache_behaviour():
    es = engine(corpus(120), cache_requests=2)
    cache = lambda: es.stats()["cache"]["request"]
    r1 = es.search("w1 w2", k=5)
    r2 = es.search("w1 w2", k=5)
    assert cache()["hits"] == 1 and cache()["misses"] == 1
    assert [(h.id, h.score) for h in r1] == [(h.id, h.score) for h in r2] and r1[0] is not r2[0]
    r1[0].parts["mutated"] = True
    assert "mutated" not in es.search("w1 w2", k=5)[0].parts          # callers can't poison the cache
    es.search("w1", k=5, filters={"brand": "a", "price": {"gte": 3}})
    es.search("w1", k=5, filters={"price": {"gte": 3}, "brand": "a"})   # same filters, other key order
    assert cache()["hits"] == 3
    es.search("w3", k=5); es.search("w4", k=5)                          # capacity 2: oldest evicted
    assert cache()["entries"] == 2
    misses = cache()["misses"]
    es.search("w1 w2", k=5)
    assert cache()["misses"] == misses + 1
    for change in (lambda: es.index({"id": 9999, "title": "w1", "body": "w1"}),
                   lambda: es.delete(9999),
                   lambda: es.force_merge(),
                   lambda: setattr(es, "search_analyzer", simple_analyzer())):
        es.search("w1 w2", k=5)
        assert cache()["entries"] >= 1
        change()
        assert cache()["entries"] == 0
    for _ in range(2):                                                  # errors are never cached
        try:
            es.search("w1", filters={"nope": 1}); assert False
        except ValueError:
            pass
    assert cache()["entries"] == 0
    off = engine(corpus(30), cache_requests=0)
    off.search("w1"); off.search("w1")
    assert off.stats()["cache"]["request"] == {"entries": 0, "capacity": 0, "hits": 0, "misses": 0}


def test_cache_invalidated_by_changed_results():
    es = engine(corpus(60), cache_requests=8)
    before = [h.id for h in es.search("w0", k=60)]
    es.delete(before[0])
    assert before[0] not in [h.id for h in es.search("w0", k=60)]
    es.index({"id": 5000, "title": "w0 w0 w0 w0", "body": "w0 w0 w0"})
    assert es.search("w0", k=3)[0].id == 5000


@tmp
def test_mask_and_postings_caches(d):
    es = engine(corpus(280), path=d, cache_masks=2, cache_postings=10_000)
    es.commit()
    for doc in corpus(60, seed=9):                        # fresh ids would collide; shift them
        es.index({**doc, "id": 1000 + doc["id"]})
    es.flush()
    sealed = len(es.segments)
    assert sealed >= 4
    st = lambda: es.stats()["cache"]
    f = {"price": {"gte": 10}, "brand": ["a", "b"]}
    a = es.search("w1 w2", k=20, filters=f)
    assert st()["masks"]["misses"] == sealed and st()["masks"]["hits"] == 0
    b = es.search("w1 w2", k=20, filters=f)
    assert st()["masks"]["hits"] == sealed and [h.id for h in a] == [h.id for h in b]
    victim = a[0].id
    es.delete(victim)                                     # tombstones must not be baked into cached masks
    assert victim not in [h.id for h in es.search("w1 w2", k=20, filters=f)]
    for lim in (20, 30, 40):                              # 3 distinct filters, capacity 2 per segment
        es.search("w1", k=5, filters={"price": {"gte": lim}})
    assert st()["masks"]["entries"] <= 2 * sealed

    es.clear_caches()
    p0 = st()["postings"]
    assert p0["blocks"] == 0
    es.search("w1 w2 w3", k=10)
    p1 = st()["postings"]
    assert p1["misses"] > p0["misses"] and p1["blocks"] > 0
    es.search("w1 w2 w3", k=10)
    p2 = st()["postings"]
    assert p2["misses"] == p1["misses"] and p2["hits"] > p1["hits"]        # second run: all cached

    tiny = engine(corpus(280), path=tempfile.mkdtemp(), cache_postings=40)
    try:
        tiny.commit()
        for _ in range(2):
            tiny.search("w0 w1 w2 w3", k=10, operator="or")
        pc = tiny.stats()["cache"]["postings"]
        assert pc["evictions"] > 0
        for s in tiny.segments:                            # per-segment invariant of the LRU loop:
            assert s.disk._pc_weight <= 40 or len(s.disk._pc) == 1   # within cap, unless a single big block
    finally:
        shutil.rmtree(tiny.path, ignore_errors=True)
    none = engine(corpus(100), path=tempfile.mkdtemp(), cache_postings=0)
    try:
        none.commit(); none.search("w1 w2")
        assert none.stats()["cache"]["postings"]["blocks"] == 0
    finally:
        shutil.rmtree(none.path, ignore_errors=True)


@tmp
def test_old_format_manifest_rejected(d):
    es = engine(corpus(20), path=d)
    es.commit(); es.close()
    m = json.load(open(os.path.join(d, "manifest.json")))
    assert m["format"] == 3
    m["format"] = 2
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    try:
        engine([], path=d); assert False
    except ValueError as e:
        assert "format" in str(e)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
