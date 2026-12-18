import os, sys, random, shutil, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from mini_es import MiniES, simple_analyzer
from mini_es.codec import get_varint, put_varint
from mini_es.terms import fuzzy_terms

DIM = 8


def tmpdir(fn):
    def wrapper():
        d = tempfile.mkdtemp()
        try:
            fn(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    wrapper.__name__ = fn.__name__
    return wrapper


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def word_engine(path=None, n_docs=300, seed=1):
    rng = random.Random(seed)
    words = sorted({"".join(rng.choices("abcde", k=rng.randint(1, 8))) for _ in range(900)}
                   | {"café", "naïve", "हिंदी", "zz"})
    es = MiniES(analyzer=simple_analyzer(), path=path, max_buffered_docs=10_000)
    for i in range(n_docs):
        es.index({"id": i, "title": " ".join(rng.sample(words, 2)), "body": " ".join(rng.choices(words, k=12))})
    return es, words


def test_varint_roundtrip():
    rng = random.Random(0)
    nums = [0, 1, 127, 128, 255, 16383, 16384, 2 ** 32, 2 ** 63] + [rng.randrange(2 ** 40) for _ in range(500)]
    buf = bytearray()
    for n in nums:
        put_varint(buf, n)
    pos, out = 0, []
    for _ in nums:
        v, pos = get_varint(buf, pos)
        out.append(v)
    assert out == nums and pos == len(buf)
    one = bytearray(); put_varint(one, 127); two = bytearray(); put_varint(two, 128)
    assert len(one) == 1 and len(two) == 2                  # 7 bits per byte


@tmpdir
def test_term_dict_disk_equals_memory(d):
    mem, _ = word_engine()
    disk, _ = word_engine(path=d)
    disk.commit()
    sm, sd = mem._buffer, disk.segments[0]
    assert sm.disk is None and sd.disk is not None and sd.indexes is None   # RAM copy dropped
    for f in ("title", "body"):
        tm, td = sm.term_dict(f), sd.term_dict(f)
        truth = list(tm.seek(""))
        assert len(truth) > 200 and len(sd.disk.term_dict(f).firsts) > 5      # many blocks
        assert list(td.seek("")) == truth
        for t, df in truth:
            e = td.lookup(t)
            assert e and e[1] == df
        assert td.lookup("zzzzzzzz") is None and td.lookup("") is None
        rng = random.Random(5)
        for _ in range(60):
            x = "".join(rng.choices("abcdez", k=rng.randint(0, 5)))
            want = [t for t, _ in truth if t >= x][:7]
            assert [t for t, _ in list(__import__("itertools").islice(td.seek(x), 7))] == want


@tmpdir
def test_fuzzy_matches_bruteforce(d):
    mem, words = word_engine()
    disk, _ = word_engine(path=d)
    disk.commit()
    terms = [t for t, _ in mem._buffer.term_dict("body").seek("")]
    rng = random.Random(9)
    for _ in range(40):
        q = rng.choice(terms)
        q = "".join(c if rng.random() > 0.2 else rng.choice("abcde") for c in q) + rng.choice(["", "a"])
        for dist in (1, 2):
            truth = {t for t in terms if lev(q, t) <= dist}
            for eng in (mem, disk):
                got = {t for t, _ in fuzzy_terms(eng.segments[0].term_dict("body") if eng is disk
                                                 else eng._buffer.term_dict("body"), q, dist, limit=10 ** 6)}
                assert got == truth, (q, dist)
    # prefix_len pins the first chars
    td = mem._buffer.term_dict("body")
    got = {t for t, _ in fuzzy_terms(td, "abcd", 2, prefix_len=2, limit=10 ** 6)}
    assert got == {t for t in terms if lev("abcd", t) <= 2 and t.startswith("ab")}


def small_engine(path=None, analyzer=None):
    es = MiniES(analyzer=analyzer or simple_analyzer(), path=path)
    for i, t in enumerate(["quick brown fox", "quickly now", "quack quack", "quilt shop", "slow turtle",
                           "running shoes", "a quiet quest"]):
        es.index({"id": i, "title": t, "body": ""})
    return es


@tmpdir
def test_prefix_wildcard_fuzzy_queries(d):
    for es in (small_engine(), small_engine(path=d)):
        ids = lambda q, **kw: sorted(h.id for h in es.search(q, **kw))
        assert ids("qui*") == [0, 1, 3, 6]                # quick, quickly, quilt, quiet
        assert ids("quick*") == [0, 1]
        assert ids("qu?ck") == [0, 2]                      # quick, quack
        assert ids("q*k") == [0, 2]
        assert ids("quik~1") == [0]                        # one insertion from 'quick'
        assert ids("quik~") == [0]                         # AUTO: 4 chars -> 1 edit
        assert ids("quick~0") == [0]                       # ~0 = exact
        assert ids("slo* turtle", operator="and") == [4]
        assert ids("qui* fox", operator="and") == [0]
        assert ids("*uick") == [0]                         # leading wildcard works (full scan)
        assert ids('"quick brown" qui*') == [0]            # phrase required, prefix optional
        assert ids("zzz*") == []
        for bad in ("*", "??", "**"):
            try:
                es.search(bad); assert False
            except ValueError:
                pass
        if es.path: es.commit()
    # with equal tf/length, an exact hit outranks a 1-edit neighbour (neighbours are down-weighted)
    e2 = MiniES(analyzer=simple_analyzer())
    e2.index({"id": 1, "title": "quack", "body": ""})
    e2.index({"id": 0, "title": "quick", "body": ""})
    assert [h.id for h in e2.search("quick~1")] == [0, 1]


def test_patterns_see_stemmed_terms():
    es = MiniES()                                          # default English analyzer
    es.index({"id": 1, "title": "running shoes", "body": "x"})
    assert [h.id for h in es.search("run*")] == [1]        # indexed term is 'run'
    assert es.search("runn*") == []                        # ...so this can't match (same as ES)
    assert [t for t, _ in es.terms("title", "r")] == ["run"]


@tmpdir
def test_disk_scores_identical_to_memory(d):
    mem, _ = word_engine()
    disk, _ = word_engine(path=d)
    disk.commit()
    rng = random.Random(3)
    terms = [t for t, _ in mem._buffer.term_dict("body").seek("")]
    for _ in range(25):
        q = " ".join(rng.sample(terms, 3))
        for kw in ({}, {"operator": "and"}):
            a = [(h.id, round(h.score, 9)) for h in mem.search(q, k=15, **kw)]
            b = [(h.id, round(h.score, 9)) for h in disk.search(q, k=15, **kw)]
            assert a == b
        ph = '"%s %s"' % tuple(rng.sample(terms, 2))
        assert [(h.id, round(h.score, 9)) for h in mem.search(ph)] == [(h.id, round(h.score, 9)) for h in disk.search(ph)]
    assert {h.id: h.source for h in mem.search(terms[0], k=5)} == {h.id: h.source for h in disk.search(terms[0], k=5)}


@tmpdir
def test_stored_fields_and_norms_roundtrip(d):
    es = MiniES(path=d, max_buffered_docs=10_000)
    docs = [{"id": i, "title": f"título {i} हिंदी", "body": f"body {i} " * (i % 5 + 1), "n": i * 1.5} for i in range(70)]
    for doc in docs:
        es.index(doc)
    mem_norms = es._buffer.norms("body")[:]
    es.commit(); es.close()
    es2 = MiniES(path=d, max_buffered_docs=10_000)
    seg = es2.segments[0]
    assert all(es2.get(i) == docs[i] for i in range(70))            # spans 5 compressed chunks
    assert seg.norms("body") == mem_norms
    assert len(seg.sources) == 70 and list(seg.sources)[69] == docs[69]


@tmpdir
def test_merge_mixed_disk_memory_and_orphan_gc(d):
    es = MiniES(path=d, analyzer=simple_analyzer(), max_buffered_docs=10_000, merge_factor=99)
    for i in range(30):
        es.index({"id": i, "title": f"alpha{i % 3} beta", "body": f"doc {i}"})
    es.commit()
    for i in range(30, 60):
        es.index({"id": i, "title": f"alpha{i % 3} beta", "body": f"doc {i}"})
    es.commit()
    for i in range(60, 75):
        es.index({"id": i, "title": f"alpha{i % 3} beta", "body": f"doc {i}"})
    es.flush()                                       # 2 on-disk segments + 1 in-memory sealed one
    es.delete(5); es.delete(40)
    before = [(h.id, round(h.score, 9)) for h in es.search("alpha1 beta", k=100)]
    assert len(es.segments) == 3 and sum(s.disk is not None for s in es.segments) == 2
    es.force_merge()
    assert len(es.segments) == 1 and es.segments[0].num_docs == 73
    assert before == [(h.id, round(h.score, 9)) for h in es.search("alpha1 beta", k=100)]
    es.commit()
    metas = [f for f in os.listdir(d) if f.endswith(".meta.json")]
    assert len(metas) == 1                           # merged-away segments' files are gone
    # crash leftovers: stray segment files + a torn tmp file are cleaned up on open
    for stray in ("seg_000777.meta.json", "seg_000777.post", "seg_000001.dict.tmp"):
        open(os.path.join(d, stray), "w").write("junk")
    es.close()
    es2 = MiniES(path=d, analyzer=simple_analyzer())
    left = sorted(f for f in os.listdir(d) if f.startswith("seg_") and f.endswith((".tmp", ".meta.json")))
    assert len(left) == 1 and es2.stats()["live_docs"] == 73


@tmpdir
def test_stats_and_old_format_rejected(d):
    es = MiniES(path=d)
    es.index({"id": 1, "title": "x", "body": "y"})
    assert es.stats()["buffer_docs"] == 1
    es.commit()
    st = es.stats()["segments"][0]
    assert st["on_disk"] and st["disk_bytes"] > 0
    es.close()
    import json
    m = json.load(open(os.path.join(d, "manifest.json")))
    m["format"] = 1
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    try:
        MiniES(path=d); assert False
    except ValueError as e:
        assert "format" in str(e)


# ------------------------------------------------------------ doc values
SCHEMA = {"price": "float", "year": "int", "brand": "keyword"}
BRANDS = ["acme", "bolt", "cyan"]


def product_docs(n=60, seed=2):
    rng = random.Random(seed)
    docs = []
    for i in range(n):
        d = {"id": i, "title": f"widget model {i}", "body": "a fine widget"}
        if rng.random() > 0.15: d["price"] = round(rng.uniform(5, 100), 2)
        if rng.random() > 0.15: d["year"] = rng.randint(2015, 2026)
        if rng.random() > 0.15: d["brand"] = rng.choice(BRANDS)
        docs.append(d)
    return docs


def brute(docs, pred):
    return sorted(d["id"] for d in docs if pred(d))


@tmpdir
def test_doc_values_filters(d):
    docs = product_docs()
    mem = MiniES(doc_values=SCHEMA, max_buffered_docs=17, merge_factor=99)
    disk = MiniES(doc_values=SCHEMA, path=d, max_buffered_docs=17, merge_factor=99)
    for doc in docs:
        mem.index(doc); disk.index(doc)
    disk.commit()
    cases = [
        ({"price": {"gte": 20, "lt": 60}}, lambda x: "price" in x and 20 <= x["price"] < 60),
        ({"year": 2020}, lambda x: x.get("year") == 2020),
        ({"year": [2018, 2019]}, lambda x: x.get("year") in (2018, 2019)),
        ({"brand": "bolt"}, lambda x: x.get("brand") == "bolt"),
        ({"brand": ["acme", "cyan"], "year": {"gt": 2020}},
         lambda x: x.get("brand") in ("acme", "cyan") and x.get("year", 0) > 2020),
        ({"price": {"lte": 30}, "brand": "nope"}, lambda x: False),
    ]
    for es in (mem, disk):
        assert len(es.segments) >= 3
        for filters, pred in cases:
            got = sorted(h.id for h in es.search("widget", k=100, filters=filters))
            assert got == brute(docs, pred), filters
            only_filter = sorted(h.id for h in es.search(filters=filters, k=100))   # no text at all
            assert only_filter == brute(docs, pred), filters


@tmpdir
def test_doc_values_sort_update_merge_reload(d):
    docs = product_docs()
    es = MiniES(doc_values=SCHEMA, path=d, max_buffered_docs=13, merge_factor=99)
    for doc in docs:
        es.index(doc)

    def order(es, **kw):
        return [h.id for h in es.search("widget", k=100, **kw)]

    def expect(key, desc=False):
        have = [x for x in docs if key(x) is not None]
        miss = [x["id"] for x in docs if key(x) is None]
        have.sort(key=lambda x: (key(x), x["id"]), reverse=False)
        if desc:
            have = sorted(have, key=lambda x: key(x), reverse=True)   # stable: ties keep id order
        return [x["id"] for x in have] + sorted(miss)

    assert order(es, sort=["price:asc"])[:40] == [i for i in expect(lambda x: x.get("price"))][:40]
    desc_ids = order(es, sort=["price:desc"])
    prices = [next(x for x in docs if x["id"] == i).get("price") for i in desc_ids]
    present = [p for p in prices if p is not None]
    assert present == sorted(present, reverse=True) and prices[len(present):] == [None] * (len(prices) - len(present))
    multi = order(es, sort=["brand:asc", "price:desc"])
    by_id = {x["id"]: x for x in docs}
    seq = [(by_id[i].get("brand"), by_id[i].get("price")) for i in multi]
    have = [s for s in seq if s[0] is not None]
    assert [s[0] for s in have] == sorted(s[0] for s in have)
    for b in BRANDS:
        grp = [p for br, p in have if br == b and p is not None]
        assert grp == sorted(grp, reverse=True)
    hits = es.search("widget", k=3, sort=["year:desc"])
    assert hits[0].parts["sort"][0] == max(x["year"] for x in docs if "year" in x)
    before = order(es, sort=["price:asc"])
    es.index({"id": 0, "title": "widget model 0", "body": "a fine widget", "price": 0.01})   # update changes the column
    assert order(es, sort=["price:asc"])[0] == 0
    es.delete(1)
    es.force_merge(); es.commit(); es.close()
    es2 = MiniES(doc_values=SCHEMA, path=d)
    assert order(es2, sort=["price:asc"])[0] == 0 and 1 not in order(es2)
    acme = [x for x in docs if x.get("brand") == "acme" and x["id"] not in (0, 1)]
    cheapest = min((x["price"] for x in acme if "price" in x), default=None)
    first = es2.search(filters={"brand": "acme"}, sort=["price:asc"], k=1)[0]
    assert first.parts["sort"][0] == cheapest             # filter-only + sort, after merge + reload
    try:
        MiniES(doc_values={"price": "int"}, path=d); assert False
    except ValueError:
        pass


def test_doc_values_validation_and_errors():
    es = MiniES(doc_values=SCHEMA)
    es.index({"id": 1, "title": "widget", "body": "b", "price": 9.5, "year": 2020, "brand": "acme"})
    old = es.get(1)
    for bad in ({"price": "cheap"}, {"year": 2020.5}, {"brand": 7}, {"year": True}, {"price": float("nan")}, {"year": 2 ** 70}):
        try:
            es.index({"id": 1, "title": "widget", "body": "b", **bad}); assert False, bad
        except ValueError:
            pass
    assert es.get(1) == old and es.stats()["live_docs"] == 1
    for kw in ({"filters": {"nope": 1}}, {"filters": {"price": {"approx": 3}}}, {"filters": {"brand": 5}},
               {"sort": ["nope:asc"]}, {"sort": ["price:sideways"]}):
        try:
            es.search("widget", **kw); assert False, kw
        except ValueError:
            pass
    try:
        MiniES(doc_values={"x": "bool"}); assert False
    except ValueError:
        pass
    assert es.search("widget", filters={"price": 9.5})[0].id == 1


@tmpdir
def test_filtered_vector_and_hybrid(d):
    rng = np.random.default_rng(0)
    es = MiniES(vector_dim=DIM, doc_values={"brand": "keyword", "price": "float"}, path=d,
                max_buffered_docs=60, merge_factor=99)
    vecs, brand = {}, {}
    for i in range(240):
        v = rng.standard_normal(DIM)
        vecs[i] = v / np.linalg.norm(v)
        brand[i] = "rare" if i in (3, 77, 200) else BRANDS[i % 3]
        es.index({"id": i, "title": f"item {i}", "body": "thing", "brand": brand[i],
                  "price": float(i), "vector": v.tolist()})
    es.commit()
    q = rng.standard_normal(DIM); qn = q / np.linalg.norm(q)

    def exact(pred, k):
        ids = [i for i in vecs if pred(i)]
        return [i for i in sorted(ids, key=lambda i: -float(vecs[i] @ qn))][:k]

    # moderately selective -> filtered HNSW traversal
    got = [h.id for h in es.search(vector=q.tolist(), k=5, ef=200, filters={"brand": "acme"})]
    want = exact(lambda i: brand[i] == "acme", 5)
    assert all(brand[i] == "acme" for i in got) and len(set(got) & set(want)) >= 4
    # very selective -> exact fallback, must be perfect
    got = [h.id for h in es.search(vector=q.tolist(), k=5, filters={"brand": "rare"})]
    assert got == exact(lambda i: brand[i] == "rare", 5) and len(got) == 3
    # numeric range + vector
    got = [h.id for h in es.search(vector=q.tolist(), k=4, ef=200, filters={"price": {"lt": 20}})]
    assert all(i < 20 for i in got) and len(got) == 4
    # hybrid: both retrievers honour the filter
    hy = es.search("item", vector=q.tolist(), k=10, filters={"brand": ["rare", "bolt"]})
    assert hy and all(brand[h.id] in ("rare", "bolt") for h in hy)
    try:
        es.search("item", vector=q.tolist(), sort=["price:asc"]); assert False
    except ValueError:
        pass
    # deleting a vector doc removes it from filtered results too
    es.delete(77)
    assert 77 not in [h.id for h in es.search(vector=q.tolist(), k=5, filters={"brand": "rare"})]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
