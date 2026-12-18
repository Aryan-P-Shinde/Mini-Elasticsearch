"""Skip-aware postings cursors + dynamic pruning (block-max WAND).

A term's postings are split into blocks of PBLOCK docs. Per block we know:
  last   - the block's last doc id          (lets us skip blocks by binary search)
  maxf   - the largest term frequency in it   (together these two give a cheap
  mindl  - the shortest doc length in it        upper bound on any BM25 score in it)
BM25 grows with tf and shrinks with doc length, so bm25(maxf, mindl) can never
be beaten by a doc in that block. The bound is evaluated at QUERY time with the
index-wide idf/avgdl, so nothing stats-dependent is stored on disk.

Anything with `df, n_blocks, last, maxf, mindl, block(i)->(docs, freqs)` is a
"term postings view": MemTermPostings here, DiskTermPostings in storage.py.
"""
import heapq
from bisect import bisect_left

from .scoring import bm25

PBLOCK = 128                 # docs per postings block (stored in each segment's meta)
NO_MORE = 1 << 62
_EPS = 1.0 + 1e-9            # keeps float rounding from ever making a bound too low
COUNTERS = {"scored": 0, "blocks": 0}      # docs fully scored / blocks decoded (tests, bench)


class MemTermPostings:
    """View over an in-memory posting list (the write buffer)."""

    def __init__(self, plist, doc_lens):
        self.df = len(plist)
        pb = PBLOCK
        docs = [p.doc_id for p in plist]
        freqs = [p.freq for p in plist]
        self._docs = [docs[i:i + pb] for i in range(0, self.df, pb)]
        self._freqs = [freqs[i:i + pb] for i in range(0, self.df, pb)]
        self.n_blocks = len(self._docs)
        self.last = [b[-1] for b in self._docs]
        self.maxf = [max(b) for b in self._freqs]
        self.mindl = [min(doc_lens[d] for d in b) for b in self._docs]

    def block(self, i: int):
        return self._docs[i], self._freqs[i]


class PostingsCursor:
    """Forward-only iterator with skipping. `doc` is -1 before the first
    advance() and NO_MORE after the end. Blocks are decoded lazily."""
    __slots__ = ("tp", "blk", "docs", "freqs", "pos", "doc", "_last")

    def __init__(self, tp):
        self.tp = tp
        self.blk = -1
        self.docs = self.freqs = None
        self.pos = 0
        self.doc = -1
        self._last = tp.last

    def advance(self, target: int) -> int:
        """Move to the first doc >= target (never backwards)."""
        if self.doc >= target:
            return self.doc
        if self.blk < 0 or self._last[self.blk] < target:
            i = bisect_left(self._last, target, max(self.blk, 0))
            if i >= self.tp.n_blocks:
                self.doc = NO_MORE
                return NO_MORE
            self.docs, self.freqs = self.tp.block(i)
            COUNTERS["blocks"] += 1
            self.blk = i
            self.pos = 0
        j = bisect_left(self.docs, target, self.pos)
        self.pos = j
        self.doc = self.docs[j]
        return self.doc

    @property
    def freq(self) -> int:
        return self.freqs[self.pos]

    def shallow(self, target: int):
        """(last_doc, maxf, mindl) of the block holding the first doc >= target,
        without decoding it. None if nothing >= target remains."""
        i = bisect_left(self._last, target, max(self.blk, 0))
        if i >= self.tp.n_blocks:
            return None
        return self._last[i], self.tp.maxf[i], self.tp.mindl[i]


class TermScorer:
    """One term's cursor + everything needed to score and bound it."""
    __slots__ = ("cur", "idf", "w", "norms", "avgdl", "k1", "b", "ub")

    def __init__(self, cur, idf, w, norms, avgdl, k1, b):
        self.cur, self.idf, self.w = cur, idf, w
        self.norms, self.avgdl, self.k1, self.b = norms, avgdl, k1, b
        tp = cur.tp
        self.ub = max(self.bound(mf, md) for mf, md in zip(tp.maxf, tp.mindl))

    def bound(self, maxf: int, mindl: int) -> float:
        return self.w * bm25(maxf, mindl, self.avgdl, self.idf, self.k1, self.b) * _EPS

    def score(self) -> float:
        c = self.cur
        return self.w * bm25(c.freq, self.norms[c.doc], self.avgdl, self.idf, self.k1, self.b)


class GroupScorer:
    """One query group in one field: alternatives (synonyms / prefix or fuzzy
    expansions) scored as the BEST alternative, times the field boost. Several
    GroupScorers add up, which is exactly the engine's scoring model."""
    __slots__ = ("sc", "boost", "doc", "ub", "cost")

    def __init__(self, scorers, boost: float):
        self.sc, self.boost, self.doc = scorers, boost, -1
        self.ub = boost * max(s.ub for s in scorers)
        self.cost = sum(s.cur.tp.df for s in scorers)

    def advance(self, target: int) -> int:
        if self.doc >= target:
            return self.doc
        doc = NO_MORE
        for s in self.sc:
            d = s.cur.advance(target)
            if d < doc:
                doc = d
        self.doc = doc
        return doc

    def score(self) -> float:
        best, d = 0.0, self.doc
        for s in self.sc:
            if s.cur.doc == d:
                v = s.score()
                if v > best:
                    best = v
        return self.boost * best

    def block_info(self, target: int):
        """(upper bound, last doc it holds for) for docs >= target."""
        ub, last, seen = 0.0, NO_MORE, False
        for s in self.sc:
            info = s.cur.shallow(target)
            if info is None:
                continue
            seen = True
            l, mf, md = info
            v = s.bound(mf, md)
            if v > ub:
                ub = v
            if l < last:
                last = l
        return (self.boost * ub, last) if seen else (0.0, NO_MORE)


def wand_topk(groups, k: int, accept):
    """Block-Max WAND: exact top-k by score without scoring every match.

    Keep groups sorted by current doc. The "pivot" is the first doc some prefix
    of groups could possibly beat the current k-th best score with (sum of
    their upper bounds > theta). Docs before the pivot can't make it, so those
    cursors jump straight to the pivot. Before scoring the pivot we tighten the
    bound with per-block maxima and, if even that can't beat theta, skip whole
    blocks. Returns [(doc, score)] best first, ties to the lower doc id
    (identical to exhaustive scoring)."""
    heap: list[tuple[float, int]] = []                  # min-heap of (score, -doc)
    for g in groups:
        g.advance(0)
    while True:
        active = [g for g in groups if g.doc < NO_MORE]
        if not active:
            break
        active.sort(key=lambda g: g.doc)
        full = len(heap) >= k
        theta = heap[0][0] if full else -1.0
        acc, p = 0.0, -1
        for i, g in enumerate(active):
            acc += g.ub
            if acc > theta:
                p = i
                break
        if p < 0:
            break
        pivot = active[p].doc
        while p + 1 < len(active) and active[p + 1].doc == pivot:
            p += 1
        if full:                                        # block-max check
            sumb, end = 0.0, NO_MORE
            for g in active[:p + 1]:
                ub_b, last_b = g.block_info(pivot)
                sumb += ub_b
                if last_b < end:
                    end = last_b
            if sumb <= theta:
                nxt = end + 1
                if p + 1 < len(active) and active[p + 1].doc < nxt:
                    nxt = active[p + 1].doc
                for g in active[:p + 1]:
                    g.advance(nxt)
                continue
        if active[0].doc == pivot:                      # everyone up to pivot is here: score it
            if accept(pivot):
                s = 0.0
                for g in active:
                    if g.doc != pivot:
                        break
                    s += g.score()
                COUNTERS["scored"] += 1
                item = (s, -pivot)
                if not full:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
            for g in active:
                if g.doc != pivot:
                    break
                g.advance(pivot + 1)
        else:                                           # jump the most valuable laggard to the pivot
            lag = max((g for g in active[:p + 1] if g.doc < pivot), key=lambda g: g.ub)
            lag.advance(pivot)
    return [(-nd, s) for s, nd in sorted(heap, reverse=True)]


def conjunction(units, accept) -> dict[int, float]:
    """Leapfrog AND over skip-capable cursors: only blocks that can contain a
    doc present in EVERY unit get decoded. Returns {doc: summed score}."""
    out: dict[int, float] = {}
    if not units:
        return out
    units = sorted(units, key=lambda u: u.cost)         # drive from the rarest
    lead = units[0]
    doc = lead.advance(0)
    while doc < NO_MORE:
        target, aligned = doc, True
        for u in units[1:]:
            d = u.advance(target)
            if d > target:
                target, aligned = d, False
                break
        if aligned:
            if accept(doc):
                COUNTERS["scored"] += 1
                out[doc] = sum(u.score() for u in units)
            doc = lead.advance(doc + 1)
        else:
            doc = lead.advance(target)
    return out
