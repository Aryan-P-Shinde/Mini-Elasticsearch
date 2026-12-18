"""Segments: the unit of immutability.

Lifecycle:  buffer (in-memory, accepts adds) --seal()--> immutable
            --save()--> committed to the binary format and DROPPED from RAM
            (reads then come lazily from mmapped files) --merge--> new segment

Every read the engine needs goes through the methods below, which dispatch to
the in-memory structures or the on-disk reader, so the engine doesn't care
which one it has. Once sealed, postings and the vector graph never change; the
only mutable thing is the `deleted` tombstone set.
"""
import json
import os
import re
from collections import OrderedDict

import numpy as np

from .hll import hash_str
from .hnsw import HNSW
from .index import InvertedIndex, Posting
from .postings import MemTermPostings
from .storage import DiskSegment, seg_base, write_segment


def _write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # atomic on POSIX/Windows


class Segment:
    def __init__(self, seg_id: int, fields, vector_cfg: dict | None = None,
                 dv_schema: dict | None = None, cache_postings: int = 200_000, fst_fields=(), fst_suffix_fields=()):
        self.seg_id = seg_id
        self.fst_fields = tuple(fst_fields)          # fields whose dictionary also gets an FST when written
        self.fst_suffix_fields = tuple(fst_suffix_fields)    # ...and a reversed-term FST (for *suffix wildcards)
        self.cache_postings = cache_postings
        self._mask_cache: OrderedDict = OrderedDict()   # filter masks (sealed segments only)
        self._hash_cache: dict = {}                     # keyword field -> uint64 hash per dictionary term
        self.fields = tuple(fields)
        self.vector_cfg = vector_cfg
        self.vec: HNSW | None = HNSW(**vector_cfg) if vector_cfg else None
        self.dv_schema = dict(dv_schema or {})
        self.indexes: dict[str, InvertedIndex] | None = {f: InvertedIndex() for f in self.fields}
        self._dv: dict[str, list] | None = {f: [] for f in self.dv_schema}
        self.ext_ids: list = []
        self.sources = []                      # list while buffering, StoredFields on disk
        self.deleted: set[int] = set()
        self.live_len = {f: 0 for f in self.fields}  # total token len of live docs
        self.sealed = False
        self.saved = False
        self.del_dirty = False
        self.disk: DiskSegment | None = None

    # ---- stats ----
    @property
    def num_docs(self) -> int:
        return len(self.ext_ids)

    @property
    def live_docs(self) -> int:
        return len(self.ext_ids) - len(self.deleted)

    # ---- reads (memory or disk) ----
    def term_fst(self, field: str, reverse: bool = False):
        return self.disk.fst(field, reverse) if self.disk else None
    def term_dict(self, field: str):
        return self.disk.term_dict(field) if self.disk else self.indexes[field].term_dict()

    def live_postings(self, field: str, term: str, positions: bool = False):
        """Postings minus tombstoned docs. Without `positions`, disk postings
        carry positions=None (skips decoding the .pos file)."""
        if self.disk:
            pl = self.disk.postings(field, term, positions)
        else:
            pl = self.indexes[field].postings.get(term, [])
        if self.deleted:
            return [p for p in pl if p.doc_id not in self.deleted]
        return pl

    def postings_view(self, field: str, term: str):
        """Skip-structured view of a term's postings (all docs incl. tombstoned;
        callers filter), or None if the term isn't in this segment."""
        if self.disk:
            return self.disk.term_postings(field, term)
        pl = self.indexes[field].postings.get(term)
        return MemTermPostings(pl, self.indexes[field].doc_lens) if pl else None

    def doc_freq(self, field: str, term: str) -> int:
        if not self.deleted:
            if self.disk:
                e = self.disk.term_dict(field).lookup(term)
                return e[1] if e else 0
            return len(self.indexes[field].postings.get(term, ()))
        return len(self.live_postings(field, term))

    def norms(self, field: str):
        return self.disk.norms(field) if self.disk else self.indexes[field].doc_lens

    def _dv_type(self, field: str, kinds) -> str:
        typ = self.dv_schema.get(field)
        if typ not in kinds:
            raise ValueError(f"'{field}' is not a {'/'.join(kinds)} doc-values field")
        return typ

    def dv_numeric(self, field: str):
        """(values ndarray, present bool ndarray), one entry per local doc."""
        typ = self._dv_type(field, ("int", "float", "date"))
        if self.disk:
            return self.disk.dv_numeric(field)
        vals = self._dv[field]
        present = np.array([v is not None for v in vals], dtype=bool)
        arr = np.array([v if v is not None else 0 for v in vals],
                       dtype=np.float64 if typ == "float" else np.int64)
        return arr, present

    def dv_keyword(self, field: str):
        """(sorted unique terms, ords ndarray with -1 = missing)."""
        self._dv_type(field, ("keyword",))
        if self.disk:
            return self.disk.dv_keyword(field)
        vals = self._dv[field]
        terms = sorted({v for v in vals if v is not None})
        rank = {t: i for i, t in enumerate(terms)}
        return terms, np.array([rank[v] if v is not None else -1 for v in vals], dtype=np.int32)

    def keyword_hashes(self, field: str) -> np.ndarray:
        """64-bit hash of every dictionary term of a keyword doc-values field, indexed by
        ordinal. Computed once and cached on sealed segments (their columns never change),
        so repeated cardinality aggregations stop re-hashing the same strings."""
        terms, _ = self.dv_keyword(field)
        h = self._hash_cache.get(field) if self.sealed else None
        if h is None:
            h = np.fromiter((hash_str(t) for t in terms), dtype=np.uint64, count=len(terms))
            if self.sealed:
                self._hash_cache[field] = h
        return h

    def dv_value(self, field: str, local: int):
        if self.dv_schema[field] == "keyword":
            terms, ords = self.dv_keyword(field)
            o = int(ords[local])
            return None if o < 0 else terms[o]
        vals, present = self.dv_numeric(field)
        return vals[local].item() if present[local] else None

    # ---- writes ----
    def add(self, ext_id, source: dict, analyzed: dict, vector=None, dv: dict | None = None) -> int:
        assert not self.sealed, "segment is immutable"
        if vector is not None:
            if self.vec is None:
                raise ValueError("vectors are not enabled on this index")
            self.vec._prep(vector)           # validate BEFORE mutating anything
        local = len(self.ext_ids)
        self.ext_ids.append(ext_id)
        self.sources.append(source)
        for f in self.fields:
            tokens = analyzed[f]
            self.indexes[f].add(local, tokens)
            self.live_len[f] += len(tokens)
        for f in self.dv_schema:
            self._dv[f].append((dv or {}).get(f))
        if vector is not None:
            self.vec.add(local, vector)      # hnsw ext id == segment-local doc id
        return local

    def delete(self, local: int) -> bool:
        if local in self.deleted:
            return False
        self.deleted.add(local)
        self.del_dirty = True
        for f in self.fields:
            self.live_len[f] -= self.norms(f)[local]
        if self.vec is not None:
            self.vec.delete(local)
        return True

    def seal(self) -> None:
        self.sealed = True

    # ---- persistence ----
    def save(self, directory: str) -> None:
        assert self.sealed
        base = seg_base(directory, self.seg_id)
        if not self.saved:
            if self.vec is not None and self.vec.n:
                self.vec.save(base + ".vec.npz")
            write_segment(self, directory)           # meta.json last = segment commit marker
            self.disk = DiskSegment(directory, self.seg_id, self.cache_postings)
            self.indexes, self._dv = None, None      # free the RAM copy
            self.sources = self.disk.stored
            self.saved = True
        if self.del_dirty:
            _write_json(base + ".del.json", sorted(self.deleted))
            self.del_dirty = False

    def disk_bytes(self) -> int | None:
        return sum(self.disk.meta["sizes"].values()) if self.disk else None

    def close(self) -> None:
        if self.disk:
            self.disk.close()

    def remove_files(self, directory: str) -> None:
        self.close()
        prefix = f"seg_{self.seg_id:06d}."
        for name in os.listdir(directory):
            if name.startswith(prefix):
                os.remove(os.path.join(directory, name))

    @classmethod
    def load(cls, directory: str, seg_id: int, vector_cfg: dict | None = None,
             dv_schema: dict | None = None, cache_postings: int = 200_000) -> "Segment":
        disk = DiskSegment(directory, seg_id, cache_postings)
        seg = cls(seg_id, disk.meta["fields"], vector_cfg, dv_schema, cache_postings)
        seg.disk = disk
        seg.indexes, seg._dv = None, None
        seg.ext_ids = disk.meta["ext_ids"]
        seg.sources = disk.stored
        base = seg_base(directory, seg_id)
        if os.path.exists(base + ".del.json"):
            with open(base + ".del.json") as f:
                seg.deleted = set(json.load(f))
        vec_path = base + ".vec.npz"
        if vector_cfg and os.path.exists(vec_path):
            seg.vec = HNSW.load(vec_path)
            for local in seg.deleted:        # tombstones may be newer than the graph file
                seg.vec.delete(local)
        for f in seg.fields:
            norms = disk.norms(f)
            seg.live_len[f] = disk.meta["total_len"][f] - sum(norms[d] for d in seg.deleted)
        seg.sealed = seg.saved = True
        return seg


def gc_orphans(directory: str, live_ids: set[int]) -> None:
    """Remove files of segments that aren't in the manifest (crash leftovers,
    merged-away segments whose cleanup didn't finish) and stray .tmp files."""
    for name in os.listdir(directory):
        m = re.match(r"seg_(\d+)\.", name)
        if name.endswith(".tmp") or (m and int(m.group(1)) not in live_ids):
            os.remove(os.path.join(directory, name))


def merge_segments(new_id: int, segs: list[Segment], fields,
                   vector_cfg: dict | None = None, dv_schema: dict | None = None,
                   cache_postings: int = 200_000, fst_fields=(), fst_suffix_fields=()) -> Segment:
    """Merge via the read API, so any mix of in-memory and on-disk inputs works
    (no re-analysis). Drops tombstoned docs and renumbers local ids. Posting
    lists stay sorted because we append segment by segment and each remap is
    monotonic. HNSW graphs can't be spliced, so the vector graph is rebuilt."""
    out = Segment(new_id, fields, vector_cfg, dv_schema, cache_postings, fst_fields, fst_suffix_fields)
    remaps = []
    for s in segs:
        remap = {}
        norms = {f: s.norms(f) for f in out.fields}
        for local in range(s.num_docs):
            if local in s.deleted:
                continue
            remap[local] = len(out.ext_ids)
            out.ext_ids.append(s.ext_ids[local])
            out.sources.append(s.sources[local])
            for f in out.fields:
                dl = norms[f][local]
                out.indexes[f].doc_lens.append(dl)
                out.live_len[f] += dl
            for f in out.dv_schema:
                out._dv[f].append(s.dv_value(f, local))
        remaps.append(remap)
    for f in out.fields:
        dst = out.indexes[f].postings
        for s, remap in zip(segs, remaps):
            for term, _ in s.term_dict(f).seek(""):
                pl = s.live_postings(f, term, positions=True)
                if not pl:
                    continue
                lst = dst.setdefault(term, [])
                for p in pl:
                    lst.append(Posting(remap[p.doc_id], p.freq, p.positions))
    if out.vec is not None:
        for s, remap in zip(segs, remaps):
            if s.vec is None:
                continue
            for old_local, new_local in remap.items():   # ascending order
                node = s.vec.id2node.get(old_local)
                if node is not None:
                    out.vec.add(new_local, s.vec.vector_at(node))
    out.seal()
    return out
