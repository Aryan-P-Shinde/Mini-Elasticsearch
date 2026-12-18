"""In-memory inverted index for ONE field of ONE segment: the write buffer.

Doc ids are segment-local (0..n-1, insertion order), so posting lists are
always sorted. Once a segment is committed this structure is written to disk
(storage.py) and dropped from RAM; the engine then reads postings back lazily.
"""
from bisect import bisect_left
from dataclasses import dataclass


@dataclass
class Posting:
    doc_id: int
    freq: int
    positions: list[int] | None   # None when the caller didn't ask for positions


class MemTermDict:
    """Same interface as the on-disk dictionary: sorted-order seek()."""

    def __init__(self, index: "InvertedIndex"):
        self._index = index
        self._sorted: list[str] = []
        self._n = -1

    def _terms(self) -> list[str]:
        if self._n != len(self._index.postings):      # terms are never removed
            self._sorted = sorted(self._index.postings)
            self._n = len(self._index.postings)
        return self._sorted

    def seek(self, term: str = ""):
        """Yield (term, doc_freq) for every term >= `term`, in sorted order."""
        ts = self._terms()
        post = self._index.postings
        for i in range(bisect_left(ts, term), len(ts)):
            t = ts[i]
            yield t, len(post[t])

    def __len__(self) -> int:
        return len(self._index.postings)


class InvertedIndex:
    def __init__(self):
        self.postings: dict[str, list[Posting]] = {}
        self.doc_lens: list[int] = []  # norms, indexed by local doc id
        self._td = MemTermDict(self)

    def add(self, doc_id: int, tokens: list[tuple[str, int]]) -> None:
        assert doc_id == len(self.doc_lens), "doc ids must be added in order"
        by_term: dict[str, list[int]] = {}
        for term, pos in tokens:
            by_term.setdefault(term, []).append(pos)
        for term, positions in by_term.items():
            self.postings.setdefault(term, []).append(
                Posting(doc_id, len(positions), positions)
            )
        self.doc_lens.append(len(tokens))

    def term_dict(self) -> MemTermDict:
        return self._td
