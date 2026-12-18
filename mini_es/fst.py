"""A minimal acyclic finite-state automaton ("FST" in the Lucene sense) over a sorted term dictionary.

Built incrementally from sorted input (Daciuk, Mihov, Watson & Watson), which yields the *minimal* automaton:
terms share prefixes AND suffixes ("-ing", "-tion" are stored once). Each edge also carries the number of terms
that sort before it under its parent (a "numbered" automaton), so a term maps to its ORDINAL and back without
storing any payload in the automaton: df and posting offsets live in arrays indexed by ordinal.

    FST.build(sorted_terms) -> bytes           FST(bytes_or_mmap) reads it with zero copy (memoryview casts)
    fst.lookup(term) -> ordinal | None         fst.term(ordinal) -> str
    fst.items() / prefix() / wildcard() / fuzzy()   enumerate in sorted order, pruned by an automaton

Queries are walks of the automaton intersected with a query automaton, so only matching paths are visited:
`fuzzy` uses a memoised Levenshtein automaton (`Levenshtein`, usable on its own), `wildcard` an NFA simulation.
Everything is UTF-8 aware: edit distance and `?` count characters, not bytes (the walk assembles each
character from its bytes before stepping the automaton).

Layout (little endian, all sections 4-byte aligned): 48-byte header, first_edge[n_nodes+1] u32,
final[n_nodes] u8 (padded), labels[n_edges] u8 (padded), targets[n_edges] u32, skips[n_edges] u32.
Nodes are numbered children-first, so the root is the last node.
"""
import gc
import struct
import zlib
from array import array

import numpy as np

MAGIC = b"MFST"
ZMAGIC = b"MFSZ"                       # compressed container: magic, u32 raw length, zlib(byte-shuffled raw FST)
_HDR = struct.Struct("<4sIQQQQ")        # magic, version, n_terms, n_nodes, n_edges, root
_UTF8_LEN = [1] * 0x80 + [0] * 0x40 + [2] * 0x20 + [3] * 0x10 + [4] * 0x10      # by leading byte (0 = continuation)


def _pad4(n: int) -> int:
    return (n + 3) & ~3


class _Node:
    __slots__ = ("edges", "final", "id")

    def __init__(self):
        self.edges: list = []           # [(byte, _Node)] ascending by byte
        self.final = False
        self.id = -1


def build(terms, compress: bool = False) -> bytes:
    """`terms`: iterable of unique strings in ascending order (UTF-8 byte order == code point order).

    compress=True wraps the result for disk: the 32-bit words are split into byte planes (the high bytes of node ids and
    skips are mostly zero, which zlib then removes) and deflated. Measured on 310k terms: 8.69 MB -> 1.86 MB (6 B/term,
    smaller than the front-coded dictionary), opened in ~27 ms (one inflate; no per-edge parsing). The reader inflates into
    memory, so a compressed FST costs RAM instead of mmap'ed page cache; the raw form opens with zero copy."""
    was_enabled = gc.isenabled()
    gc.disable()                        # millions of short-lived nodes: the cyclic GC only slows this down (~1.7x)
    try:
        raw = _build(terms)
    finally:
        if was_enabled:
            gc.enable()
    if not compress:
        return raw
    planes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4).T.tobytes()
    return ZMAGIC + struct.pack("<I", len(raw)) + zlib.compress(planes, 6)


def _inflate(buf) -> bytes:
    (n,) = struct.unpack_from("<I", buf, 4)
    planes = np.frombuffer(zlib.decompress(bytes(memoryview(buf)[8:])), dtype=np.uint8)
    raw = planes.reshape(4, -1).T.tobytes()
    if len(raw) != n:
        raise ValueError("corrupt compressed FST")
    return raw


def _build(terms) -> bytes:
    register: dict = {}
    order: list[_Node] = []             # registration order = children before parents
    root = _Node()
    unchecked: list = []                # [(parent, byte, child)] along the last term
    prev = b""
    n_terms = 0

    def minimize(down_to: int) -> None:
        while len(unchecked) > down_to:
            parent, ch, child = unchecked.pop()
            sig = (child.final, tuple((b, n.id) for b, n in child.edges))
            hit = register.get(sig)
            if hit is not None:
                parent.edges[-1] = (ch, hit)
            else:
                child.id = len(order)
                order.append(child)
                register[sig] = child

    for term in terms:
        w = term.encode("utf-8")
        if w <= prev and n_terms:
            raise ValueError(f"terms must be unique and sorted ascending (got {term!r} after {prev!r})")
        cp = 0
        m = min(len(prev), len(w))
        while cp < m and prev[cp] == w[cp]:
            cp += 1
        minimize(cp)
        node = unchecked[-1][2] if unchecked else root
        for b in w[cp:]:
            nxt = _Node()
            node.edges.append((b, nxt))
            unchecked.append((node, b, nxt))
            node = nxt
        node.final = True
        prev = w
        n_terms += 1
    minimize(0)
    root.id = len(order)
    order.append(root)

    counts = [0] * len(order)           # terms reachable from each node (children are numbered first)
    first_edge, final, labels, targets, skips = array("I", [0]), bytearray(), bytearray(), array("I"), array("I")
    for node in order:
        total = 1 if node.final else 0
        for b, child in node.edges:
            labels.append(b)
            targets.append(child.id)
            skips.append(total)         # terms sorting before this edge: our own (if final) + earlier siblings
            total += counts[child.id]
        counts[node.id] = total
        first_edge.append(len(labels))
        final.append(1 if node.final else 0)
    out = bytearray(_HDR.pack(MAGIC, 1, n_terms, len(order), len(labels), root.id))
    out += b"\0" * (48 - len(out))
    for blob in (first_edge.tobytes(), bytes(final), bytes(labels), targets.tobytes(), skips.tobytes()):
        out += blob
        out += b"\0" * (_pad4(len(blob)) - len(blob))
    return bytes(out)


class Levenshtein:
    """Memoised Levenshtein automaton for one query. A state is the DP row clamped at max_d+1 (so the state space is
    finite and small); a transition depends only on WHICH positions of the query the next character equals, so
    `step` is a dict lookup after warm-up instead of an O(len(q)) loop. `step` returns None for a dead state."""

    def __init__(self, q: str, max_d: int):
        self.q, self.n, self.d, self.cap = q, len(q), max_d, max_d + 1
        self.masks: dict[str, int] = {}
        for j, c in enumerate(q):
            self.masks[c] = self.masks.get(c, 0) | (1 << j)
        self.start = tuple(min(j, self.cap) for j in range(self.n + 1))
        self._trans: dict = {}

    def step(self, row: tuple, ch: str):
        key = (row, self.masks.get(ch, 0))
        try:
            return self._trans[key]
        except KeyError:
            pass
        mask, cap, n = key[1], self.cap, self.n
        new = [min(row[0] + 1, cap)]
        lo = new[0]
        for j in range(1, n + 1):
            v = min(new[j - 1] + 1, row[j] + 1, row[j - 1] + (0 if (mask >> (j - 1)) & 1 else 1), cap)
            new.append(v)
            if v < lo:
                lo = v
        res = tuple(new) if lo <= self.d else None
        self._trans[key] = res
        return res

    def distance(self, row: tuple):
        """Edit distance of the text consumed so far, or None if it exceeds max_d."""
        return row[self.n] if row[self.n] <= self.d else None


class _Wildcard:
    """`*` any run, `?` any one character: NFA simulation with memoised transitions (state = frozenset of positions)."""

    def __init__(self, pat: str):
        self.pat, self.n = pat, len(pat)
        self._trans: dict = {}
        self.start = self._close({0})

    def _close(self, s: set) -> frozenset:
        out, todo = set(s), list(s)
        while todo:
            i = todo.pop()
            if i < self.n and self.pat[i] == "*" and i + 1 not in out:
                out.add(i + 1)
                todo.append(i + 1)
        return frozenset(out)

    def step(self, state: frozenset, ch: str):
        key = (state, ch)
        try:
            return self._trans[key]
        except KeyError:
            pass
        nxt = set()
        for i in state:
            if i < self.n:
                p = self.pat[i]
                if p == "*":
                    nxt.add(i)
                elif p == "?" or p == ch:
                    nxt.add(i + 1)
        res = self._close(nxt) if nxt else None
        self._trans[key] = res
        return res

    def accepts(self, state: frozenset):
        return True if self.n in state else None


class FST:
    def __init__(self, buf):
        if bytes(memoryview(buf)[:4]) == ZMAGIC:
            buf = _inflate(buf)
        mv = memoryview(buf)
        magic, version, n_terms, n_nodes, n_edges, root = _HDR.unpack_from(mv, 0)
        if magic != MAGIC or version != 1:
            raise ValueError("not a mini-es FST")
        self.n_terms, self.n_nodes, self.n_edges, self.root = n_terms, n_nodes, n_edges, root
        pos = 48
        self.first_edge = mv[pos:pos + 4 * (n_nodes + 1)].cast("I")
        pos += 4 * (n_nodes + 1)
        self.final = mv[pos:pos + n_nodes]
        pos += _pad4(n_nodes)
        self.labels = bytes(mv[pos:pos + n_edges])              # bytes.find() scans a node's edges at C speed
        pos += _pad4(n_edges)
        self.targets = mv[pos:pos + 4 * n_edges].cast("I")
        pos += 4 * n_edges
        self.skips = mv[pos:pos + 4 * n_edges].cast("I")
        self._mv = mv

    build = staticmethod(build)

    def __len__(self) -> int:
        return self.n_terms

    def release(self) -> None:
        """Drop the memoryviews so the underlying mmap can be closed."""
        for mv in (self.first_edge, self.final, self.targets, self.skips, self._mv):
            mv.release()

    # ------------------------------------------------------------ exact
    def lookup(self, term: str):
        """Ordinal of `term` (its rank in sorted order, from 0) or None."""
        fe, lab, tgt, sk = self.first_edge, self.labels, self.targets, self.skips
        node, ordinal = self.root, 0
        for b in term.encode("utf-8"):
            e = lab.find(b, fe[node], fe[node + 1])
            if e < 0:
                return None
            ordinal += sk[e]
            node = tgt[e]
        return ordinal if self.final[node] else None

    def term(self, ordinal: int) -> str:
        if not 0 <= ordinal < self.n_terms:
            raise IndexError(ordinal)
        fe, lab, tgt, sk = self.first_edge, self.labels, self.targets, self.skips
        node, out = self.root, bytearray()
        while True:
            if self.final[node]:
                if ordinal == 0:
                    return out.decode("utf-8")
            lo, hi = fe[node], fe[node + 1]
            e = lo                                          # last edge whose skip <= ordinal (skips ascend)
            for k in range(lo, hi):
                if sk[k] <= ordinal:
                    e = k
                else:
                    break
            ordinal -= sk[e]
            out.append(lab[e])
            node = tgt[e]

    # ------------------------------------------------------------ the walk
    def _walk(self, node, path: bytearray, state, aut, limit, with_ord_base=0):
        """Depth-first, edges in byte order => results in sorted order. `aut` is None (accept everything below `node`)
        or an automaton with step(state, ch) -> state|None and accepts(state) -> value|None. Yields (term, value)."""
        fe, lab, tgt, fin = self.first_edge, self.labels, self.targets, self.final
        path = bytearray(path)
        stack = []                                         # frames: [edge_idx, edge_end, state, pending, has_byte]
        emitted = 0

        def emit_here(nd, st, pending):
            if pending or not fin[nd]:
                return None
            if aut is None:
                return True
            return aut.accepts(st)

        v = emit_here(node, state, b"")
        if v is not None:
            yield path.decode("utf-8"), v
            emitted += 1
            if emitted >= limit:
                return
        stack.append([fe[node], fe[node + 1], state, b"", False, node])
        while stack:
            fr = stack[-1]
            e, end = fr[0], fr[1]
            if e >= end:
                stack.pop()
                if fr[4]:
                    path.pop()
                continue
            fr[0] = e + 1
            b = lab[e]
            child = tgt[e]
            path.append(b)
            pending = fr[3] + bytes((b,)) if fr[3] or b >= 0x80 else b""
            if pending:
                need = _UTF8_LEN[pending[0]]
                if len(pending) < need:                    # mid-character: walk on without stepping the automaton
                    stack.append([fe[child], fe[child + 1], fr[2], pending, True, child])
                    continue
                ch, pending = pending.decode("utf-8"), b""
            else:
                ch = chr(b)
            if aut is None:
                st = None
            else:
                st = aut.step(fr[2], ch)
                if st is None:
                    path.pop()
                    continue
            v = emit_here(child, st, pending)
            if v is not None:
                yield path.decode("utf-8"), v
                emitted += 1
                if emitted >= limit:
                    return
            stack.append([fe[child], fe[child + 1], st, pending, True, child])

    def _descend(self, prefix: str):
        """(node, path) after consuming `prefix` exactly, or None if no term starts with it."""
        fe, lab, tgt = self.first_edge, self.labels, self.targets
        node = self.root
        for b in prefix.encode("utf-8"):
            e = lab.find(b, fe[node], fe[node + 1])
            if e < 0:
                return None
            node = tgt[e]
        return node

    # ------------------------------------------------------------ queries
    def items(self):
        """Every (term, ordinal)-less term in sorted order, as (term, True) pairs (use lookup() for ordinals)."""
        return self._walk(self.root, b"", None, None, float("inf"))

    def terms(self) -> list[str]:
        return [t for t, _ in self.items()]

    def prefix(self, prefix: str, limit: int) -> list[str]:
        node = self._descend(prefix)
        if node is None:
            return []
        return [t for t, _ in self._walk(node, prefix.encode("utf-8"), None, None, limit)]

    def wildcard(self, pat: str, limit: int) -> list[str]:
        aut = _Wildcard(pat)
        lit = next((i for i, c in enumerate(pat) if c in "*?"), len(pat))
        prefix = pat[:lit]
        node = self._descend(prefix)
        if node is None:
            return []
        state = aut.start
        for ch in prefix:                                   # advance the automaton over the literal prefix
            state = aut.step(state, ch)
        return [t for t, _ in self._walk(node, prefix.encode("utf-8"), state, aut, limit)]

    def fuzzy(self, q: str, max_d: int, prefix_len: int = 0, limit: int = 50) -> list[tuple[str, int]]:
        """All terms within Levenshtein distance max_d of q as [(term, distance)] sorted by (distance, term);
        the first `prefix_len` characters must match exactly."""
        aut = Levenshtein(q, max_d)
        base = q[:prefix_len]
        node = self._descend(base)
        if node is None:
            return []
        state = aut.start
        for ch in base:
            state = aut.step(state, ch)
            if state is None:
                return []

        class _A:                                           # adapts Levenshtein to the walk's interface
            step = staticmethod(aut.step)
            accepts = staticmethod(aut.distance)
        found = [(t, d) for t, d in self._walk(node, base.encode("utf-8"), state, _A, float("inf"))]
        found.sort(key=lambda x: (x[1], x[0]))
        return found[:limit]


def wildcard_via_reversed(rev: FST, pat: str, limit: int) -> list[str]:
    """`*suffix` wildcards: match the REVERSED pattern against an FST of reversed terms, so the literal suffix becomes a
    literal prefix the walk can seek to. Returns what the forward scan would: the first `limit` matches in forward sorted
    order. That needs every match (the reversed walk yields them in reversed order), so use it for selective suffixes."""
    matches = [t[::-1] for t in rev.wildcard(pat[::-1], float("inf"))]
    matches.sort()
    return matches[:limit]
