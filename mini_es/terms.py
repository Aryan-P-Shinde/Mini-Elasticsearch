"""Multi-term queries over a sorted term dictionary: prefix, wildcard, fuzzy.

All three work against anything with `seek(term)` -> iterator of (term, df) in
sorted order (the in-memory buffer and the on-disk block dictionary both do).
Sorted order is what makes prefix queries a range scan and lets fuzzy matching
skip whole swaths of the dictionary instead of testing every term.
"""
import re

from .fst import Levenshtein


def auto_distance(n: int) -> int:
    """Elasticsearch's AUTO fuzziness: 0-2 chars exact, 3-5 -> 1 edit, 6+ -> 2."""
    return 0 if n <= 2 else 1 if n <= 5 else 2


def prefix_terms(td, prefix: str, limit: int) -> list[str]:
    out = []
    for t, _ in td.seek(prefix):
        if not t.startswith(prefix):
            break
        out.append(t)
        if len(out) >= limit:
            break
    return out


def wildcard_regex(pat: str):
    rx = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pat)
    return re.compile(rx + r"\Z", re.S)


def wildcard_terms(td, pat: str, limit: int) -> list[str]:
    """`*` = any run, `?` = one char. The literal prefix before the first
    wildcard narrows the scan to a range; a leading wildcard scans everything."""
    lit = next((i for i, c in enumerate(pat) if c in "*?"), len(pat))
    prefix = pat[:lit]
    rx = wildcard_regex(pat)
    out = []
    for t, _ in td.seek(prefix):
        if prefix and not t.startswith(prefix):
            break
        if rx.match(t):
            out.append(t)
            if len(out) >= limit:
                break
    return out


def fuzzy_terms_dp(td, q: str, max_d: int, prefix_len: int = 0, limit: int = 50):
    """Reference implementation (kept for tests and benchmarks; `fuzzy_terms` below is the one in use).

    All dictionary terms within Levenshtein distance `max_d` of `q`, as
    [(term, distance)] sorted by (distance, term).

    Walks the sorted dictionary keeping one DP row per character of the current
    term. Consecutive terms share prefixes, so rows are reused. As soon as every
    cell of a row exceeds max_d, no term with that prefix can match, so we seek
    past the whole prefix range. `prefix_len` forces the first N chars to match
    exactly (ES's prefix_length), which shrinks the scan further."""
    n = len(q)
    base = q[:prefix_len]
    rows = [list(range(n + 1))]
    cur = ""
    it = td.seek(base)
    found = []
    while True:
        try:
            t, _ = next(it)
        except StopIteration:
            break
        if not t.startswith(base):
            break
        cp = 0
        m = min(len(cur), len(t))
        while cp < m and cur[cp] == t[cp]:
            cp += 1
        del rows[cp + 1:]
        cur = cur[:cp]
        pruned_at = -1
        for i in range(cp, len(t)):
            prev = rows[-1]
            ch = t[i]
            row = [prev[0] + 1]
            for j in range(1, n + 1):
                row.append(min(row[j - 1] + 1, prev[j] + 1,
                               prev[j - 1] + (0 if q[j - 1] == ch else 1)))
            rows.append(row)
            cur += ch
            if min(row) > max_d:
                pruned_at = i
                break
        if pruned_at >= 0:
            pref = t[: pruned_at + 1]
            it = td.seek(pref[:-1] + chr(ord(pref[-1]) + 1))   # first term past this prefix
            continue
        if rows[-1][n] <= max_d:
            found.append((t, rows[-1][n]))
    found.sort(key=lambda x: (x[1], x[0]))
    return found[:limit]


def fuzzy_terms(td, q: str, max_d: int, prefix_len: int = 0, limit: int = 50):
    """All dictionary terms within Levenshtein distance `max_d` of `q`, as [(term, distance)] sorted by (distance, term).

    The same sorted-scan-with-seek as `fuzzy_terms_dp` (rows shared between neighbouring terms, whole prefix ranges
    skipped once no match is possible), but each character step is a memoised Levenshtein-automaton transition (one dict
    lookup) instead of an O(len(q)) DP row: ~1.5x faster. Segments written with an FST (engine `fst_fields`) use
    `FST.fuzzy` instead, which is ~10x faster still."""
    lev = Levenshtein(q, max_d)
    base = q[:prefix_len]
    states = [lev.start]
    cur = ""
    it = td.seek(base)
    found = []
    while True:
        try:
            t, _ = next(it)
        except StopIteration:
            break
        if not t.startswith(base):
            break
        cp = 0
        m = min(len(cur), len(t))
        while cp < m and cur[cp] == t[cp]:
            cp += 1
        del states[cp + 1:]
        cur = cur[:cp]
        pruned_at = -1
        for i in range(cp, len(t)):
            st = lev.step(states[-1], t[i])
            if st is None:
                pruned_at = i
                break
            states.append(st)
            cur += t[i]
        if pruned_at >= 0:
            pref = t[: pruned_at + 1]
            it = td.seek(pref[:-1] + chr(ord(pref[-1]) + 1))
            continue
        d = lev.distance(states[-1])
        if d is not None:
            found.append((t, d))
    found.sort(key=lambda x: (x[1], x[0]))
    return found[:limit]
