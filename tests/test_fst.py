import mmap, os, random, re, sys, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_es.fst import FST, Levenshtein, build
from mini_es.terms import fuzzy_terms, fuzzy_terms_dp, wildcard_regex


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def vocab(n=4000, seed=0, unicode_too=True):
    rng = random.Random(seed)
    letters = "abcdefghilmnoprstu"
    words = {"".join(rng.choice(letters) for _ in range(rng.randint(2, 9))) for _ in range(n)}
    words |= {w + s for w in list(words)[:300] for s in ("ing", "ed", "tion", "s")}      # shared suffixes
    if unicode_too:
        words |= {"café", "naïve", "cafe", "résumé", "नमस्ते", "नमस्कार", "भारत", "भारतीय", "日本語", "日本", "x\U0001F600y", "a\U0001F600"}
    return sorted(words)


def test_roundtrip_lookup_term_items_and_ordinals():
    terms = vocab()
    f = FST(build(terms))
    assert len(f) == len(terms) and f.terms() == terms
    for i in random.Random(1).sample(range(len(terms)), 600):
        assert f.lookup(terms[i]) == i and f.term(i) == terms[i]
    for bad in ("zzzzzzzz", "ab\u00e9", "", "caf", "cafés", "नम"):
        if bad not in terms:
            assert f.lookup(bad) is None, bad
    assert [f.lookup(t) for t in terms] == list(range(len(terms)))            # ordinals are the sorted ranks
    try:
        f.term(len(terms)); assert False
    except IndexError:
        pass


def test_edge_cases_empty_single_empty_string_and_bad_input():
    assert FST(build([])).terms() == [] and FST(build([])).lookup("a") is None
    one = FST(build(["only"]))
    assert one.terms() == ["only"] and one.lookup("only") == 0 and one.term(0) == "only"
    with_empty = FST(build(["", "a", "ab"]))
    assert with_empty.terms() == ["", "a", "ab"] and with_empty.lookup("") == 0 and with_empty.lookup("ab") == 2
    for bad in (["b", "a"], ["a", "a"]):
        try:
            build(bad); assert False
        except ValueError:
            pass


def test_the_automaton_is_minimal_it_shares_suffixes_not_just_prefixes():
    words = sorted(w + s for w in ("walk", "talk", "work", "park", "bark", "mark") for s in ("ing", "ed", "s", ""))
    f = FST(build(words))
    trie = {""}
    for w in words:
        trie |= {w[:i] for i in range(1, len(w) + 1)}
    assert f.n_nodes < len(trie) * 0.6, (f.n_nodes, len(trie))
    assert f.terms() == words


def test_prefix_wildcard_match_naive_scans_incl_unicode_and_limit_order():
    terms = vocab()
    f = FST(build(terms))
    for p in ("a", "ab", "cons", "ing", "zz", "caf", "नम", "भारत", "日本", "x\U0001F600", ""):
        want = [t for t in terms if t.startswith(p)]
        assert f.prefix(p, 10 ** 9) == want, p
        assert f.prefix(p, 7) == want[:7], p                                # limit keeps SORTED order
    for pat in ("ab*", "a?c*", "*ing", "*in*", "c?f?", "?????", "*", "a*b*c", "नम*", "भारत?", "日*", "*\U0001F600*", "caf?", "x"):
        rx = wildcard_regex(pat)
        want = [t for t in terms if rx.match(t)]
        assert f.wildcard(pat, 10 ** 9) == want, pat
        assert f.wildcard(pat, 5) == want[:5], pat


def test_fuzzy_matches_brute_force_levenshtein_in_characters_not_bytes():
    terms = vocab(2500, seed=3)
    f = FST(build(terms))
    rng = random.Random(4)
    queries = rng.sample(terms, 25) + ["cafe", "nmaste", "नमस्त", "भारत", "日本語x", "abcde", "x\U0001F600z", "zzz", "a"]
    for q in queries:
        for d in (0, 1, 2):
            for pl in (0, 1):
                want = sorted(((t, lev(q, t)) for t in terms if lev(q, t) <= d and t.startswith(q[:pl])),
                              key=lambda x: (x[1], x[0]))
                assert f.fuzzy(q, d, pl, limit=10 ** 9) == want, (q, d, pl)
                assert f.fuzzy(q, d, pl, limit=3) == want[:3]


def test_levenshtein_automaton_agrees_with_the_dp_and_memoises():
    rng = random.Random(5)
    for _ in range(200):
        q = "".join(rng.choice("abcxyz") for _ in range(rng.randint(0, 7)))
        t = "".join(rng.choice("abcxyz") for _ in range(rng.randint(0, 8)))
        for d in (0, 1, 2, 3):
            a, row = Levenshtein(q, d), None
            row = a.start
            for ch in t:
                row = a.step(row, ch)
                if row is None:
                    break
            got = None if row is None else a.distance(row)
            want = lev(q, t)
            assert got == (want if want <= d else None), (q, t, d, got, want)
    a = Levenshtein("hello", 2)
    for w in ("hallo", "hullo", "yello", "jello"):
        r = a.start
        for ch in w:
            r = a.step(r, ch)
    assert len(a._trans) < 20                                               # equal-pattern transitions are shared


def test_the_scan_based_fuzzy_with_the_memoised_automaton_equals_the_dp_reference():
    from bisect import bisect_left
    terms = vocab(2500, seed=13)

    class TD:                                                               # the interface the engine's dictionaries share
        def seek(self, t=""):
            return ((x, 1) for x in terms[bisect_left(terms, t):])
    td, rng = TD(), random.Random(8)
    for q in rng.sample(terms, 20) + ["cafe", "नमस्त", "x\U0001F600", "zz"]:
        for d in (0, 1, 2):
            for pl in (0, 2):
                assert fuzzy_terms(td, q, d, pl, 10 ** 9) == fuzzy_terms_dp(td, q, d, pl, 10 ** 9), (q, d, pl)


def test_works_zero_copy_over_an_mmap_and_survives_reopen():
    terms = vocab(1500, seed=7)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.fst")
        open(p, "wb").write(build(terms))
        with open(p, "rb") as fh:
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            f = FST(mm)
            assert f.terms() == terms and f.lookup(terms[700]) == 700
            assert f.fuzzy("abcd", 1, 0, 5) == FST(build(terms)).fuzzy("abcd", 1, 0, 5)
            del f                                                           # release the views before closing the map
            import gc; gc.collect()
            mm.close()


# ------------------------------------------------------------------ inside the engine
def _engine(path=None, fst=False, buffered=60, merge_factor=3):
    from mini_es import MiniES, simple_analyzer
    return MiniES(analyzer=simple_analyzer(), path=path, max_buffered_docs=buffered, merge_factor=merge_factor, fst_fields=fst)


def _load(es, n=400, seed=2):
    rng = random.Random(seed)
    words = vocab(900, seed=11, unicode_too=True)
    docs = [{"id": i, "title": " ".join(rng.sample(words, 3)), "body": " ".join(rng.sample(words, 12))} for i in range(n)]
    for d in docs:
        es.index(d)
    return docs


QUERIES = ["abcd~", "consu~2", "?ec*", "??a*", "ab*", "*ing", "caf~", "नमस्त~", "भारत*", "title:ab?d*", "unfamiliarr~", "ing*",
           "\"abc de\"", "a?c*d"]


def _results(es):
    return [[(h.id, round(h.score, 9)) for h in es.search(q, k=15)] for q in QUERIES]


def test_engine_results_are_identical_with_and_without_fsts_across_flush_merge_reopen_and_deletes():
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        plain, fast = _engine(d1, False), _engine(d2, True)
        docs = _load(plain); _load(fast)
        plain.commit(); fast.commit()                                           # segments are written (and FST'ed) on commit
        assert all(seg.term_fst("body") is not None for seg in fast.segments if seg.disk)
        assert _results(plain) == _results(fast) and any(_results(fast))
        for es in (plain, fast):
            for i in range(0, 400, 7):
                es.delete(i)
            es.commit()
        assert _results(plain) == _results(fast)
        for es in (plain, fast):
            es.force_merge()
        assert _results(plain) == _results(fast)
        fast.close(); plain.close()
        fast2 = _engine(d2, True)                                               # reopen from disk
        plain2 = _engine(d1, False)
        assert _results(plain2) == _results(fast2)
        for seg in fast2.segments:
            f = seg.term_fst("body")
            assert f is not None and f.terms() == [t for t, _ in seg.term_dict("body").seek("")]
        assert not os.path.exists(os.path.join(d1, [n for n in os.listdir(d1) if n.endswith(".dict")][0][:-5] + ".fst"))
        assert any(n.endswith(".fst") for n in os.listdir(d2))
        fast2.close(); plain2.close()                                           # closes cleanly (no exported mmap views)


def test_mixed_segments_old_without_fst_new_with_and_memory_buffer_fall_back():
    with tempfile.TemporaryDirectory() as d:
        es = _engine(d, False, merge_factor=100)
        _load(es, 200); es.commit(); es.close()
        es = _engine(d, ["body"], merge_factor=100)                                                  # FSTs switched on later, only for 'body'
        for i in range(200, 330):
            es.index({"id": i, "title": "ab cd", "body": "abcde consume running " + str(i)})
        es.commit()
        kinds = [(s.term_fst("body") is not None, s.term_fst("title") is not None) for s in es.segments]
        assert (False, False) in kinds and (True, False) in kinds                  # old plain, new body-only
        es.index({"id": 999, "title": "t", "body": "abcdf in the memory buffer"})   # buffer segment: no FST at all
        got = {h.id for h in es.search("abcd~", k=500)}
        assert 999 in got and 250 in got
        es.close()


def test_fst_fields_true_means_all_text_fields_and_unknown_names_are_ignored():
    assert _engine(None, True).fst_fields == ("title", "body")
    assert _engine(None, ["body", "nope"]).fst_fields == ("body",)
    assert _engine(None, False).fst_fields == ()


# ------------------------------------------------------------------ compressed container + reversed automaton
def test_compressed_container_is_smaller_round_trips_and_rejects_corruption():
    terms = vocab(6000, seed=21)
    raw, z = build(terms), build(terms, compress=True)
    assert len(z) < len(raw) * 0.4 and z[:4] == b"MFSZ"
    f = FST(z)
    assert f.terms() == terms and f.lookup(terms[321]) == 321 and f.term(77) == terms[77]
    assert f.fuzzy("abcd", 1, 0, 20) == FST(raw).fuzzy("abcd", 1, 0, 20)
    with tempfile.TemporaryDirectory() as d:                                     # also from an mmap
        p = os.path.join(d, "z.fst")
        open(p, "wb").write(z)
        with open(p, "rb") as fh:
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            g = FST(mm)
            assert g.terms() == terms
            g.release(); del g
            import gc; gc.collect()
            mm.close()
    bad = bytearray(z)
    bad[8:12] = b"\x00\x00\x00\x00"
    try:
        FST(bytes(bad)); assert False
    except Exception:
        pass
    assert FST(build([], compress=True)).terms() == []


def test_suffix_wildcards_through_the_reversed_automaton_equal_the_forward_scan():
    from bisect import bisect_left
    from mini_es.fst import wildcard_via_reversed
    from mini_es.terms import wildcard_terms
    terms = vocab(5000, seed=23)
    rev = FST(build(sorted(t[::-1] for t in terms)))

    class TD:
        def seek(self, t=""):
            return ((x, 1) for x in terms[bisect_left(terms, t):])
    for pat in ("*ing", "*tion", "*ed", "*?ing", "*a?c", "*s", "*xyz", "*ab*c", "*स्ते", "*कार", "*\U0001F600y", "*日本語", "*é"):
        for limit in (3, 50, 10 ** 9):
            assert wildcard_via_reversed(rev, pat, limit) == wildcard_terms(TD(), pat, limit), (pat, limit)


def test_engine_routes_selective_suffix_wildcards_to_the_reversed_fst_with_identical_results():
    import mini_es.engine as eng
    qs = ["*ing", "*tion", "*?ing", "*ndo", "*ed", "*s", "*ab?", "?ec*", "ab*", "*in*", "title:*ion"]
    calls = []
    real = eng.rfst_wildcard
    eng.rfst_wildcard = lambda *a, **k: (calls.append(a[1]), real(*a, **k))[1]
    try:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            from mini_es import MiniES, simple_analyzer
            mk = lambda path, **kw: MiniES(analyzer=simple_analyzer(), path=path, max_buffered_docs=60, merge_factor=3, **kw)
            plain, fast = mk(d1), mk(d2, fst_fields=True, fst_suffix_fields=["body", "title"])
            _load(plain); _load(fast)
            plain.commit(); fast.commit()
            def results(es):
                return [[(h.id, round(h.score, 9)) for h in es.search(q, k=15)] for q in qs]
            assert results(plain) == results(fast) and any(results(fast))
            assert {"*ing", "*tion", "*?ing", "*ndo"} <= set(calls), set(calls)        # the reversed FST really served these
            assert all(c.startswith("*") for c in calls) and "*ed" not in calls and "*s" not in calls and "*ab?" not in calls
            for es in (plain, fast):
                for i in range(0, 400, 9):
                    es.delete(i)
                es.force_merge()
            assert results(plain) == results(fast)
            fast.close(); plain.close()
            fast2, plain2 = mk(d2, fst_fields=True, fst_suffix_fields=True), mk(d1)
            assert results(plain2) == results(fast2)
            seg = fast2.segments[0]
            assert seg.term_fst("body", True) is not None
            assert seg.term_fst("body", True).terms() == sorted(t[::-1] for t, _ in seg.term_dict("body").seek(""))
            assert plain2.segments[0].term_fst("body", True) is None
            fast2.close(); plain2.close()
    finally:
        eng.rfst_wildcard = real
    assert _engine(None, False).fst_suffix_fields == ()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time(); fn(); print(f"ok {name} ({time.time()-t:.1f}s)")
