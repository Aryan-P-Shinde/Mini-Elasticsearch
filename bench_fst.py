"""FST term dictionary vs the current block dictionary, on a real vocabulary.

  python3 bench_fst.py [n_terms]      # default: all distinct words (~265k) harvested from Python's own source/docs

The vocabulary is every distinct lowercase alphabetic word (>= 2 letters) found in the Python standard library, site
packages and system docs: natural-language words, identifiers, jargon and misspellings, which is a harsher and more
realistic dictionary than an English word list. Baselines are the REAL on-disk dictionary (DiskTermDict over an mmap
of a written segment) driven by the real terms.py functions the engine uses.
"""
import collections, os, random, re, shutil, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_es import MiniES, simple_analyzer
from mini_es.fst import FST, build, wildcard_via_reversed
from mini_es.terms import fuzzy_terms, fuzzy_terms_dp, prefix_terms, wildcard_terms, auto_distance

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
SECTIONS = (sys.argv[2] if len(sys.argv) > 2 else "size,exact,prefix,wildcard,fuzzy").split(",")
N_FUZZY = int(os.environ.get("BENCH_FUZZY_QUERIES", "40"))


def harvest():
    words = collections.Counter()
    for root in ("/usr/lib/python3", "/usr/local/lib", "/usr/share/doc", "/usr/share/perl", "/usr/share/common-licenses"):
        for dp, _, fn in os.walk(root):
            for f in fn:
                if f.endswith((".py", ".txt", ".md", ".rst", ".pod", ".pm", ".html", ".1", ".copyright")) or "." not in f:
                    p = os.path.join(dp, f)
                    try:
                        if os.path.getsize(p) > 2_000_000:
                            continue
                        words.update(re.findall(r"[a-z]{2,}", open(p, encoding="utf-8", errors="ignore").read().lower()))
                    except OSError:
                        pass
    return sorted(words)


def timeit(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter(); out = fn(); best = min(best, time.perf_counter() - t)
    return best, out


def row(name, a, b, extra=""):
    print(f"  {name:<34} {a*1e6:>11.1f} us {b*1e6:>11.1f} us   x{a/b if b else 0:>6.2f}  {extra}")


def main():
    vocab = harvest()
    rng = random.Random(1)
    if len(vocab) > N:
        vocab = sorted(rng.sample(vocab, N))
    print(f"vocabulary: {len(vocab):,} distinct terms")
    tmp = tempfile.mkdtemp()
    try:
        es = MiniES(analyzer=simple_analyzer(), path=os.path.join(tmp, "idx"), max_buffered_docs=10 ** 9)
        shuffled = vocab[:]
        rng.shuffle(shuffled)
        for i in range(0, len(shuffled), 60):
            es.index({"id": i, "title": "t", "body": " ".join(shuffled[i:i + 60])})
        t = time.perf_counter(); es.commit(); t_dict = time.perf_counter() - t
        seg = es.segments[0]
        td = seg.term_dict("body")
        terms = [x for x, _ in td.seek("")]
        assert terms == vocab, (len(terms), len(vocab))

        t = time.perf_counter(); blob = build(terms); t_build = time.perf_counter() - t
        # front-coded term bytes alone (what the FST replaces), same BLOCK as storage.py
        from mini_es.storage import BLOCK
        from mini_es.codec import put_varint
        fc, prev = bytearray(), b""
        for k, w in enumerate(terms):
            wb = w.encode()
            if k % BLOCK == 0:
                prev = b""
                fc += b"\0" * 3
            sh = 0
            while sh < min(len(prev), len(wb)) and prev[sh] == wb[sh]:
                sh += 1
            put_varint(fc, sh); put_varint(fc, len(wb) - sh); fc += wb[sh:]
            prev = wb
        firsts = sum(len(terms[k].encode()) + 3 for k in range(0, len(terms), BLOCK))
        fst = FST(blob)
        print(f"\nSIZE      FST {len(blob)/1e6:.2f} MB ({len(blob)/len(terms):.1f} B/term; {fst.n_nodes:,} nodes, {fst.n_edges:,} edges)"
              f"   front-coded term bytes+index {(len(fc)+firsts)/1e6:.2f} MB ({(len(fc)+firsts)/len(terms):.1f} B/term)"
              f"   whole .dict (terms+df+offsets) {seg.disk.meta['sizes']['dict']/1e6:.2f} MB")
        # what a varint-packed FST would take on disk (the FST above is fixed-width so it can be mmap'ed with zero parsing)
        vlen = lambda v: 1 if v < 128 else 2 if v < 16384 else 3 if v < 2097152 else 4
        edges_varint = sum(1 + vlen(int(fst.skips[e])) + vlen(int(fst.targets[e])) for e in range(fst.n_edges)) \
            + fst.n_nodes * 1
        print(f"          (varint-packed FST would be about {edges_varint/1e6:.2f} MB, but must be parsed at open)")

        def open_disk():
            from mini_es.storage import DiskTermDict
            return DiskTermDict(seg.disk._maps["dict"], seg.disk.meta["terms"]["body"])
        t_open_disk, _ = timeit(open_disk)
        t_open_fst, _ = timeit(lambda: FST(blob))
        zblob = build(terms, compress=True)
        t_open_z, _ = timeit(lambda: FST(zblob))
        print(f"          compressed on disk (byte planes + zlib): {len(zblob)/1e6:.2f} MB ({len(zblob)/len(terms):.1f} B/term), "
              f"inflated at first use in {t_open_z*1e3:.0f} ms")
        print(f"BUILD     dictionary written with the whole segment: {t_dict:.2f} s   FST alone: {t_build:.2f} s")
        print(f"OPEN      DiskTermDict {t_open_disk*1e3:.2f} ms   FST {t_open_fst*1e6:.0f} us (zero copy)\n")

        print(f"{'':36} {'current':>14} {'FST':>14}   speedup")
        if "exact" in SECTIONS:
            # ---- exact lookup
            sample = rng.sample(terms, 20000)
            missing = [w + "q" for w in rng.sample(terms, 5000)]
            a, _ = timeit(lambda: [td.lookup(w) for w in sample])
            b, _ = timeit(lambda: [fst.lookup(w) for w in sample])
            row("lookup, 20k random hits", a / len(sample), b / len(sample))
            a, _ = timeit(lambda: [td.lookup(w) for w in missing])
            b, _ = timeit(lambda: [fst.lookup(w) for w in missing])
            row("lookup, 5k misses", a / len(missing), b / len(missing))
            hot = sample[:50] * 100
            a, _ = timeit(lambda: [td.lookup(w) for w in hot])
            b, _ = timeit(lambda: [fst.lookup(w) for w in hot])
            row("lookup, 50 hot terms", a / len(hot), b / len(hot))

        if "prefix" in SECTIONS:
            # ---- prefix
            for plen in (2, 3, 4):
                ps = [w[:plen] for w in rng.sample(terms, 200)]
                ps = [p for p in ps if len(p) == plen]
                a, ra = timeit(lambda: [prefix_terms(td, p, 1000) for p in ps])
                b, rb = timeit(lambda: [fst.prefix(p, 1000) for p in ps])
                assert ra == rb
                row(f"prefix, {plen} chars (limit 1000)", a / len(ps), b / len(ps), f"avg {sum(map(len, ra))/len(ra):.0f} terms")

        if "wildcard" in SECTIONS:
            # ---- wildcard
            pats = {"pre*": [w[:3] + "*" for w in rng.sample(terms, 100)],
                    "pre*suf": [w[:2] + "*" + w[-2:] for w in rng.sample(terms, 100)],
                    "?re*": [("?" + w[1:3] + "*") for w in rng.sample(terms, 100)],
                    "*ing (leading star)": ["*ing", "*tion", "*er", "*ed", "*ly"] * 4}
            rev = FST(build(sorted(t[::-1] for t in terms)))
            for name, ps in pats.items():
                a, ra = timeit(lambda: [wildcard_terms(td, p, 1000) for p in ps], repeat=2)
                b, rb = timeit(lambda: [fst.wildcard(p, 1000) for p in ps], repeat=2)
                assert ra == rb, name
                row(f"wildcard {name}", a / len(ps), b / len(ps))
            sufs = ["*ing", "*tion", "*ment", "*able", "*ness", "*ously", "*ize", "*ator"] * 3
            a, ra = timeit(lambda: [wildcard_terms(td, p, 1000) for p in sufs], repeat=2)
            b, rb = timeit(lambda: [wildcard_via_reversed(rev, p, 1000) for p in sufs], repeat=2)
            assert ra == rb
            row("wildcard *suffix (reversed FST)", a / len(sufs), b / len(sufs),
                f"avg {sum(len(x) for x in ra)/len(ra):.0f} terms returned")
            sufs2 = ["*ed", "*ly", "*s", "*e"]
            a, ra = timeit(lambda: [wildcard_terms(td, p, 1000) for p in sufs2], repeat=2)
            b, rb = timeit(lambda: [wildcard_via_reversed(rev, p, 1000) for p in sufs2], repeat=2)
            assert ra == rb
            row("wildcard 1-2 char suffix", a / len(sufs2), b / len(sufs2), "still ahead here, but it must enumerate ALL matches; the engine only routes >= 3 chars")

        if "fuzzy" in SECTIONS:
            # ---- fuzzy
            def typo(w):
                i = rng.randrange(len(w)); k = rng.random()
                return w[:i] + w[i + 1:] if k < 0.33 else w[:i] + rng.choice("abcdefghij") + w[i + 1:] if k < 0.66 else w[:i] + w[i] * 2 + w[i + 1:]
            qs = [typo(w) for w in rng.sample([x for x in terms if len(x) >= 5], N_FUZZY)]
            for label, dist_of, pl in (("AUTO fuzziness", auto_distance, 0), ("d=1", lambda n: 1, 0), ("d=2", lambda n: 2, 0),
                                       ("d=2, prefix_length 1", lambda n: 2, 1)):
                run_old = lambda: [fuzzy_terms_dp(td, q, dist_of(len(q)), pl, 50) for q in qs]
                run_dfa = lambda: [fuzzy_terms(td, q, dist_of(len(q)), pl, 50) for q in qs]
                run_fst = lambda: [fst.fuzzy(q, dist_of(len(q)), pl, 50) for q in qs]
                a, ra = timeit(run_old, repeat=1)
                c, rc = timeit(run_dfa, repeat=1)
                b, rb = timeit(run_fst, repeat=1)
                assert ra == rc == rb, label
                row(f"fuzzy {label}", a / len(qs), b / len(qs), f"scan + memoised automaton (now the default scan): {c/len(qs)*1e6:.1f} us (x{a/c:.2f})")
        es.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
