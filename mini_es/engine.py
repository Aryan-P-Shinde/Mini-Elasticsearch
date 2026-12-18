import functools
import heapq
from collections import OrderedDict, deque
import json
import math
import os
import re
import threading
from bisect import bisect_left
from dataclasses import dataclass, field

import numpy as np

from . import dates
from . import gcpause
from .analytics import finalize_all, parse_aggs
from .analyzer import Analyzer, fold_ascii
from .errors import HistoryTrimmed, StaleTerm
from .postings import GroupScorer, PostingsCursor, TermScorer, conjunction, wand_topk
from .scoring import bm25, idf
from .segment import Segment, gc_orphans, merge_segments, _write_json
from .storage import FORMAT as STORAGE_FORMAT
from .fst import wildcard_via_reversed as rfst_wildcard
from .terms import auto_distance, fuzzy_terms, prefix_terms, wildcard_terms
from .topk import top_k

_PHRASE_RE = re.compile(r'"([^"]+)"')
_FUZZY_RE = re.compile(r"^(.+?)~([0-2])?$")
_DV_TYPES = ("int", "float", "keyword", "date")


@dataclass
class Hit:
    id: object
    score: float
    source: dict
    parts: dict = field(default_factory=dict)   # per-retriever scores/ranks (debug)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o)}")


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        with self._lock:
            return fn(self, *a, **kw)
    return wrapper


def _intersect(a: list[int], b: list[int]) -> list[int]:
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i]); i += 1; j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def _intersect_all(lists: list[list[int]]) -> list[int]:
    if not lists:
        return []
    lists = sorted(lists, key=len)
    acc = lists[0]
    for nxt in lists[1:]:
        acc = _intersect(acc, nxt)
        if not acc:
            break
    return acc


def _union(lists: list[list[int]]) -> list[int]:
    return sorted(set().union(*lists)) if lists else []


def _coerce_dv(name: str, typ: str, v):
    """Validate/convert one doc-values entry. Raises ValueError (never half-applies)."""
    if v is None:
        return None
    if typ == "keyword":
        if not isinstance(v, str):
            raise ValueError(f"field '{name}' is keyword: needs a string, got {type(v).__name__}")
        return v
    if typ == "date":
        try:
            return dates.parse_date(v)
        except ValueError as exc:
            raise ValueError(f"field '{name}' is date: {exc}") from None
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"field '{name}' is {typ}: needs a number, got {type(v).__name__}")
    if typ == "int":
        if isinstance(v, (float, np.floating)) and not float(v).is_integer():
            raise ValueError(f"field '{name}' is int: got non-integer {v}")
        v = int(v)
        if not -2 ** 63 <= v < 2 ** 63:
            raise ValueError(f"field '{name}' is int: {v} out of int64 range")
        return v
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"field '{name}' is float: NaN/inf not allowed")
    return v


def parse_sort(sort, dv_schema: dict):
    """-> [(field, descending)] or None. Accepts "price:asc", "_score", (field, order), {field, order}."""
    if not sort:
        return None
    if isinstance(sort, (str, dict)):
        sort = [sort]
    spec = []
    for item in sort:
        if isinstance(item, dict):
            name, order = item["field"], item.get("order", "asc")
        elif isinstance(item, (tuple, list)):
            name, order = item
        else:
            name, _, order = str(item).partition(":")
            order = order or "asc"
        if order not in ("asc", "desc"):
            raise ValueError(f"sort order for '{name}' must be asc or desc")
        if name == "_score":
            order = order if ":" in str(item) or isinstance(item, (dict, tuple, list)) else "desc"
        elif name not in dv_schema:
            raise ValueError(f"cannot sort on '{name}': declare it in doc_values")
        spec.append((name, order == "desc"))
    return spec


class _Stats:
    """Index-wide BM25 stats across all segments. Using global N / df / avgdl
    (instead of per-segment) keeps scores identical no matter how docs happen
    to be split across segments. `override` = stats pooled across SHARDS by the
    coordinator (DFS phase), so scores are identical however docs are sharded."""

    def __init__(self, segments: list[Segment], fields, override: dict | None = None):
        self.segments = segments
        self._override = override
        if override is not None:
            self.n = override["n"]
            self.avgdl = {f: (override["len"].get(f, 0) / self.n if self.n else 0.0) for f in fields}
        else:
            self.n = sum(s.live_docs for s in segments)
            self.avgdl = {
                f: (sum(s.live_len[f] for s in segments) / self.n if self.n else 0.0)
                for f in fields
            }
        self._df: dict[tuple[str, str], int] = {}

    def df(self, field: str, term: str) -> int:
        key = (field, term)
        if key not in self._df:
            d = self._override["df"].get(field, {}).get(term) if self._override is not None else None
            self._df[key] = d if d is not None else sum(s.doc_freq(field, term) for s in self.segments)
        return self._df[key]


def _literal_suffix_len(pat: str) -> int:
    """Characters after the last wildcard metacharacter."""
    n = 0
    for c in reversed(pat):
        if c in "*?":
            break
        n += 1
    return n


class MiniES:
    """Segmented hybrid search engine (BM25 + HNSW), thread-safe via one RLock.

    write path:  index() -> translog -> in-memory buffer segment -> flush()
                 seals it -> merge policy compacts segments
                 commit(): segments are written in the binary format and
                 dropped from RAM; reads go through mmapped files
    read path:   search every segment (buffer included), per-segment top-K,
                 merge into global top-K; text + vector lists fused with RRF
    durability:  translog (replayed on open) + commit() (segment files,
                 tombstones, manifest swap; then translog is truncated)

    Text query syntax:  machine learning            -> OR of terms
                        operator="and"              -> all terms required
                        "machine learning" systems  -> phrase required
                        mach*  /  m?chine  /  machin~1   prefix / wildcard / fuzzy
    (prefix/wildcard/fuzzy match the INDEXED terms, i.e. after stemming, as in ES)

    Vectors: vector_dim=N; docs carry the embedding under `vector_field`.
    Doc values: doc_values={"price": "float", "year": "int", "brand": "keyword"}
    enables filters={...} and sort=[...] on those fields.
    """

    is_cluster = False

    def __init__(self, fields=("title", "body"), boosts=None,
                 analyzer: Analyzer | None = None, k1=1.2, b=0.75,
                 path: str | None = None, max_buffered_docs: int = 1000,
                 merge_factor: int = 4,
                 vector_dim: int | None = None, vector_field: str = "vector",
                 vector_metric: str = "cosine", hnsw_m: int = 16,
                 hnsw_ef_construction: int = 100, fsync_translog: bool = False,
                 search_analyzer: Analyzer | None = None,
                 doc_values: dict | None = None, max_expansions: int = 1000,
                 cache_requests: int = 256, cache_postings: int = 200_000,
                 cache_masks: int = 32, use_wand: bool = True,
                 wand_min_postings_per_k: int = 500, skip_min_postings: int = 4000,
                 max_buckets: int = 65536, history_ops: int = 0, fst_fields=(), fst_suffix_fields=()):
        self.fields = tuple(fields)
        self.boosts = {f: 1.0 for f in self.fields}
        self.boosts.update(boosts or {})
        self.analyzer = analyzer or Analyzer()          # index time
        self._search_analyzer = search_analyzer or self.analyzer   # query time (synonyms live here)
        self.k1, self.b = k1, b
        self.path = path
        self.max_buffered_docs = max_buffered_docs
        self.merge_factor = merge_factor
        self.max_expansions = max_expansions
        # fields whose segments also get an FST (see fst.py): ~10x faster fuzzy and leading-'?' wildcard expansion on
        # big vocabularies, at the price of a slower segment write and a larger index. True = every text field.
        self.fst_fields = self.fields if fst_fields is True else tuple(f for f in (fst_fields or ()) if f in self.fields)
        # ...and for *suffix wildcards a second FST over the reversed terms (doubles that field's FST cost, so separate)
        self.fst_suffix_fields = (self.fields if fst_suffix_fields is True
                                  else tuple(f for f in (fst_suffix_fields or ()) if f in self.fields))
        self.use_wand = use_wand
        self.max_buckets = max_buckets
        # replication: every write gets a (sequence number, primary term); recent ops are kept so lagging copies
        # can catch up. history_ops = how many ops to keep ON DISK across commits (0: truncate like a plain WAL);
        # a bounded in-memory window (>= 1024 ops) is always kept.
        self.history_ops = history_ops
        self.primary_term = 0
        self._seq = 0                  # highest op sequence number applied
        self._committed_seq = 0        # ...and the highest one already inside committed segments
        self._last_term = 0            # term of the op with number _seq
        self._history: deque = deque(maxlen=max(history_ops, 1024))
        # cost gates (measured crossovers; 0 = always use the fast path): pruning only pays
        # when the postings dwarf k, since each WAND step costs more than an exhaustive one
        self.wand_min_postings_per_k = wand_min_postings_per_k
        self.skip_min_postings = skip_min_postings
        self.cache_requests, self.cache_postings, self.cache_masks = cache_requests, cache_postings, cache_masks
        self._rcache: OrderedDict = OrderedDict()   # whole-request results; cleared on ANY change
        self._cstats = {"request_hits": 0, "request_misses": 0, "mask_hits": 0, "mask_misses": 0}
        self.vector_field = vector_field
        self.vec_cfg = (
            {"dim": vector_dim, "M": hnsw_m, "ef_construction": hnsw_ef_construction,
             "metric": vector_metric} if vector_dim else None
        )
        self.dv_schema = dict(doc_values or {})
        for name, typ in self.dv_schema.items():
            if typ not in _DV_TYPES:
                raise ValueError(f"doc_values['{name}']: type must be one of {_DV_TYPES}")
            if name in ("id", vector_field):
                raise ValueError(f"'{name}' cannot be a doc-values field")
        self.fsync_translog = fsync_translog

        self._lock = threading.RLock()
        self.segments: list[Segment] = []   # sealed
        self._next_seg_id = 0
        self._ext2loc: dict[object, tuple[Segment, int]] = {}
        self._obsolete: list[Segment] = []  # merged away; files removed on commit
        self._tlog = None

        if path:
            os.makedirs(path, exist_ok=True)
            self._load_term()
            self._load()
        self._buffer = self._new_buffer()
        if path:
            self._replay_translog()
            self._tlog = open(self._tlog_path, "a")

    @property
    def search_analyzer(self) -> Analyzer:
        return self._search_analyzer

    @search_analyzer.setter
    def search_analyzer(self, analyzer: Analyzer) -> None:
        self._search_analyzer = analyzer
        self._bump()          # same query now means something else

    def _bump(self) -> None:
        """Anything that can change search results invalidates the request cache."""
        self._rcache.clear()

    # ================= write path =================
    def _new_buffer(self) -> Segment:
        seg = Segment(self._next_seg_id, self.fields, self.vec_cfg, self.dv_schema, self.cache_postings,
                      self.fst_fields, self.fst_suffix_fields)
        self._next_seg_id += 1
        return seg

    def _dv_values(self, doc: dict) -> dict:
        return {f: _coerce_dv(f, t, doc.get(f)) for f, t in self.dv_schema.items()}

    @_locked
    def validate_doc(self, doc: dict) -> None:
        """Raise ValueError if `doc` can't be indexed (checked before anything is logged or changed)."""
        if "id" not in doc:
            raise ValueError("doc needs an 'id'")
        vec = doc.get(self.vector_field)
        if vec is not None:
            if not self.vec_cfg:
                raise ValueError("vectors are not enabled (set vector_dim)")
            self._buffer.vec._prep(vec)      # reject bad vectors before logging/deleting
        self._dv_values(doc)                 # ...and bad doc-values types

    @_locked
    def index(self, doc: dict) -> bool:
        """Add or replace a doc. Returns True if it was newly created."""
        self.validate_doc(doc)
        self._record({"op": "index", "doc": doc})
        return self._apply_index(doc)

    @_locked
    def index_many(self, docs: list[dict]) -> tuple[int, int]:
        """Validate everything first (all-or-nothing on bad input), then index. -> (created, updated)."""
        for d in docs:
            self.validate_doc(d)
        with gcpause.paused():                    # bulk work: don't let the GC re-walk a growing heap
            created = sum(1 for d in docs if self.index(d))
        return created, len(docs) - created

    def _apply_index(self, doc: dict) -> bool:
        ext_id = doc["id"]
        self._bump()
        created = ext_id not in self._ext2loc
        if not created:                      # update = tombstone old + add new
            self._apply_delete(ext_id)
        vec, source = None, doc
        if self.vec_cfg:
            vec = doc.get(self.vector_field)
            source = {k: v for k, v in doc.items() if k != self.vector_field}
        analyzed = {f: self.analyzer.analyze(str(doc.get(f) or "")) for f in self.fields}
        local = self._buffer.add(ext_id, source, analyzed, vec, self._dv_values(doc))
        self._ext2loc[ext_id] = (self._buffer, local)
        if self._buffer.num_docs >= self.max_buffered_docs:
            self.flush()
        return created

    @_locked
    def delete(self, ext_id) -> bool:
        if ext_id not in self._ext2loc:
            return False
        self._record({"op": "delete", "id": ext_id})
        return self._apply_delete(ext_id)

    def _apply_delete(self, ext_id) -> bool:
        loc = self._ext2loc.pop(ext_id, None)
        if loc is None:
            return False
        self._bump()
        seg, local = loc
        return seg.delete(local)

    @_locked
    def get(self, ext_id):
        loc = self._ext2loc.get(ext_id)
        if loc is None:
            return None
        seg, local = loc
        return seg.sources[local]

    @_locked
    def flush(self) -> None:
        """Seal the buffer into an immutable segment, then run the merge policy."""
        if self._buffer.num_docs:
            self._buffer.seal()
            self.segments.append(self._buffer)
            self._buffer = self._new_buffer()
        self._drop_empty()
        self._maybe_merge()

    def _drop_empty(self) -> None:
        keep = []
        for s in self.segments:
            (keep if s.live_docs else self._obsolete).append(s)
        self.segments = keep

    def _maybe_merge(self) -> None:
        """Tiered-ish policy: while we have >= merge_factor segments, merge the
        smallest merge_factor of them."""
        while len(self.segments) >= self.merge_factor:
            by_size = sorted(self.segments, key=lambda s: s.live_docs)
            self._merge(by_size[: self.merge_factor])

    def _merge(self, victims: list[Segment]) -> None:
        self._bump()
        with gcpause.paused():
            new = merge_segments(self._next_seg_id, victims, self.fields, self.vec_cfg,
                                 self.dv_schema, self.cache_postings, self.fst_fields, self.fst_suffix_fields)
        self._next_seg_id += 1
        ids = {id(v) for v in victims}
        self.segments = [s for s in self.segments if id(s) not in ids]
        self._obsolete.extend(victims)
        if new.num_docs:
            self.segments.append(new)
            for local, ext_id in enumerate(new.ext_ids):
                self._ext2loc[ext_id] = (new, local)
        else:
            self._obsolete.append(new)

    @_locked
    def force_merge(self) -> None:
        """Merge everything (incl. buffer) into one segment; reclaims all deletes."""
        if self._buffer.num_docs:
            self._buffer.seal()
            self.segments.append(self._buffer)
            self._buffer = self._new_buffer()
        self._drop_empty()
        if len(self.segments) > 1 or any(s.deleted for s in self.segments):
            self._merge(list(self.segments))

    # ================= durability =================
    @property
    def _tlog_path(self) -> str:
        return os.path.join(self.path, "translog.jsonl")

    def _record(self, op: dict, seq: int | None = None, term: int | None = None) -> dict:
        """Write-ahead: number the op (primary assigns; a replica passes the primary's numbers),
        remember it in the history window, and append it to the translog."""
        seq = self._seq + 1 if seq is None else seq
        term = self.primary_term if term is None else term
        entry = {"seq": seq, "term": term, **op}
        self._seq, self._last_term = seq, term
        self._history.append(entry)
        if self._tlog is not None:
            self._tlog.write(json.dumps(entry, default=_json_default) + "\n")
            self._tlog.flush()
            if self.fsync_translog:
                os.fsync(self._tlog.fileno())
        return entry

    def _replay_translog(self) -> None:
        """Re-apply ops written since the last commit. Entries at or below the manifest's
        committed_seq are already inside committed segments: they only repopulate the history
        window. (Also makes a crash between the manifest swap and the translog rewrite harmless.)"""
        if not os.path.exists(self._tlog_path):
            return
        good, corrupt = [], False
        with open(self._tlog_path) as f:
            for line in f:
                try:
                    good.append(json.loads(line))
                except json.JSONDecodeError:     # torn write at the tail
                    corrupt = True
                    break
        for e in good:
            seq = e.get("seq")
            if seq is not None:
                if seq <= self._committed_seq:
                    self._history.append(e)
                    if seq == self._committed_seq:
                        self._last_term = e.get("term", 0)
                    continue
                if seq <= self._seq:             # duplicate line (defensive)
                    continue
                self._seq, self._last_term = seq, e.get("term", 0)
                self._history.append(e)
            if e["op"] == "index":
                self._apply_index(e["doc"])
            elif e["op"] == "delete":
                self._apply_delete(e["id"])
        if corrupt:                              # drop the torn tail
            with open(self._tlog_path, "w") as f:
                for e in good:
                    f.write(json.dumps(e, default=_json_default) + "\n")

    @_locked
    def commit(self) -> None:
        if not self.path:
            raise RuntimeError("engine was created without a path")
        self.flush()
        for s in self.segments:
            s.save(self.path)                    # binary files; segment leaves RAM
        manifest = {
            "format": STORAGE_FORMAT,
            "fields": self.fields,
            "vector": self.vec_cfg,
            "analyzer": self.analyzer.config(),
            "doc_values": self.dv_schema,
            "segments": [s.seg_id for s in self.segments],
            "next_seg_id": self._next_seg_id,
            "committed_seq": self._seq,
            "last_term": self._last_term,
            "primary_term": self.primary_term,
        }
        _write_json(os.path.join(self.path, "manifest.json"), manifest)  # commit point
        for s in self._obsolete:
            s.remove_files(self.path)
        self._obsolete.clear()
        self._committed_seq = self._seq
        if self._tlog is not None:               # everything is durable -> trim the translog to the history tail
            self._tlog.close()
            keep = list(self._history)[-self.history_ops:] if self.history_ops > 0 else []
            tmp = self._tlog_path + ".tmp"
            with open(tmp, "w") as f:
                for entry in keep:
                    f.write(json.dumps(entry, default=_json_default) + "\n")
            os.replace(tmp, self._tlog_path)
            self._tlog = open(self._tlog_path, "a")

    @_locked
    def close(self) -> None:
        if self.path:
            self.commit()
            self._tlog.close()
            self._tlog = None
        for s in self.segments:
            s.close()

    def _load(self) -> None:
        mpath = os.path.join(self.path, "manifest.json")
        if not os.path.exists(mpath):
            return
        with open(mpath) as f:
            m = json.load(f)
        if m.get("format") != STORAGE_FORMAT:
            raise ValueError("index was written by an older, incompatible storage format: reindex")
        if tuple(m["fields"]) != self.fields:
            raise ValueError(f"index fields {m['fields']} != requested {list(self.fields)}")
        if m.get("analyzer") != self.analyzer.config():
            raise ValueError("index-time analyzer differs from the one this index was built with: "
                             "reindex, or open with the original analyzer")
        if m.get("vector") != self.vec_cfg:
            raise ValueError(f"index vector config {m.get('vector')} != requested {self.vec_cfg}")
        if m.get("doc_values") != self.dv_schema:
            raise ValueError(f"index doc_values {m.get('doc_values')} != requested {self.dv_schema}")
        self._next_seg_id = m["next_seg_id"]
        self._committed_seq = self._seq = m.get("committed_seq", 0)
        self._last_term = m.get("last_term", 0)
        self.primary_term = max(self.primary_term, m.get("primary_term", 0))
        for sid in m["segments"]:
            seg = Segment.load(self.path, sid, self.vec_cfg, self.dv_schema, self.cache_postings)
            self.segments.append(seg)
            for local, ext_id in enumerate(seg.ext_ids):
                if local not in seg.deleted:
                    self._ext2loc[ext_id] = (seg, local)
        gc_orphans(self.path, set(m["segments"]))

    # ================= filters / sort =================
    @staticmethod
    def _num(field, typ, v):
        if typ == "date":
            try:
                return dates.parse_date(v)
            except ValueError as exc:
                raise ValueError(f"filter on '{field}': {exc}") from None
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError(f"filter on '{field}': expected a number, got {v!r}")
        return v

    def _compile_filters(self, filters):
        if not filters:
            return None
        out = []
        for f, spec in filters.items():
            typ = self.dv_schema.get(f)
            if typ is None:
                raise ValueError(f"cannot filter on '{f}': declare it in doc_values")
            if typ == "keyword":
                if isinstance(spec, str):
                    vals = {spec}
                elif isinstance(spec, (list, tuple, set)) and all(isinstance(x, str) for x in spec):
                    vals = set(spec)
                else:
                    raise ValueError(f"filter on keyword '{f}': use a string or a list of strings")
                out.append((f, typ, ("in", vals)))
            elif isinstance(spec, dict):
                bad = set(spec) - {"gt", "gte", "lt", "lte", "eq"}
                if bad:
                    raise ValueError(f"filter on '{f}': unknown operators {sorted(bad)}")
                out.append((f, typ, ("range", {op: self._num(f, typ, v) for op, v in spec.items()})))
            elif isinstance(spec, (list, tuple, set)):
                out.append((f, typ, ("in", [self._num(f, typ, x) for x in spec])))
            else:
                out.append((f, typ, ("in", [self._num(f, typ, spec)])))
        return out

    def _parse_sort(self, sort):
        return parse_sort(sort, self.dv_schema)

    @staticmethod
    def _filter_key(filt) -> str:
        return repr([(f, typ, kind, sorted(cond.items()) if kind == "range" else sorted(cond))
                     for f, typ, (kind, cond) in filt])

    def _mask_cached(self, seg: Segment, filt, key: str) -> np.ndarray:
        """Masks only depend on immutable doc-values, so sealed segments can cache them
        (tombstones are handled separately, never baked into a mask)."""
        if not seg.sealed or self.cache_masks <= 0:
            return self._mask(seg, filt)
        c = seg._mask_cache
        m = c.get(key)
        if m is not None:
            c.move_to_end(key)
            self._cstats["mask_hits"] += 1
            return m
        self._cstats["mask_misses"] += 1
        m = c[key] = self._mask(seg, filt)
        while len(c) > self.cache_masks:
            c.popitem(last=False)
        return m

    def _mask(self, seg: Segment, filt) -> np.ndarray:
        """Boolean array over the segment's local doc ids (tombstones handled elsewhere)."""
        mask = np.ones(seg.num_docs, dtype=bool)
        for f, typ, (kind, cond) in filt:
            if typ == "keyword":
                terms, ords = seg.dv_keyword(f)
                idxs = []
                for v in cond:
                    i = bisect_left(terms, v)
                    if i < len(terms) and terms[i] == v:
                        idxs.append(i)
                m = np.isin(ords, idxs) if idxs else np.zeros(len(ords), dtype=bool)
            else:
                vals, present = seg.dv_numeric(f)
                if kind == "in":
                    m = present & np.isin(vals, cond)
                else:
                    m = present.copy()
                    if "eq" in cond:
                        m &= vals == cond["eq"]
                    if "gt" in cond:
                        m &= vals > cond["gt"]
                    if "gte" in cond:
                        m &= vals >= cond["gte"]
                    if "lt" in cond:
                        m &= vals < cond["lt"]
                    if "lte" in cond:
                        m &= vals <= cond["lte"]
            mask &= m
        return mask

    def _sorted_hits(self, cands, k, sort_spec, score_name) -> list[Hit]:
        """cands = [(score, seg, local)]. Stable multi-key sort; missing values last."""
        cands.sort(key=lambda c: (-c[0], c[1].seg_id, c[2]))     # baseline tie-break
        cols: dict = {}

        def value(c, f):
            s, seg, l = c
            if f == "_score":
                return s
            key = (id(seg), f)
            col = cols.get(key)
            if col is None:
                if self.dv_schema[f] == "keyword":
                    col = cols[key] = ("k",) + seg.dv_keyword(f)
                else:
                    col = cols[key] = ("n",) + seg.dv_numeric(f)
            if col[0] == "k":
                o = int(col[2][l])
                return None if o < 0 else col[1][o]
            return col[1][l].item() if col[2][l] else None

        for f, desc in reversed(sort_spec):
            keyed = [(value(c, f), c) for c in cands]
            present = [kv for kv in keyed if kv[0] is not None]
            missing = [kv[1] for kv in keyed if kv[0] is None]
            present.sort(key=lambda kv: kv[0], reverse=desc)   # reverse sort is still stable
            cands = [kv[1] for kv in present] + missing
        hits = []
        for c in cands[:k]:
            s, seg, l = c
            parts = {"sort": [value(c, f) for f, _ in sort_spec]}
            if score_name:
                parts[score_name] = s
            hits.append(Hit(seg.ext_ids[l], s, seg.sources[l], parts))
        return hits

    # ================= read path =================
    def _searchable(self) -> list[Segment]:
        segs = list(self.segments)
        if self._buffer.live_docs:
            segs.append(self._buffer)  # buffer is searchable immediately
        return [s for s in segs if s.live_docs]

    def _request_key(self, query, k, operator, vector, ef, fusion, rrf_k, window, weights,
                     filters, sort):
        try:
            f = json.dumps(filters, sort_keys=True, default=sorted) if filters else None
            s = json.dumps(sort) if sort else None
            v = tuple(float(x) for x in vector) if vector is not None else None
            return (query, k, operator, v, ef, fusion, rrf_k, window, tuple(weights), f, s,
                    tuple(sorted(self.boosts.items())), self.k1, self.b,
                    self.max_expansions, self.use_wand, self.wand_min_postings_per_k,
                    self.skip_min_postings)
        except (TypeError, ValueError):
            return None                      # unhashable/odd args: just don't cache

    @_locked
    def search(self, query: str | None = None, k: int = 10, operator: str = "or",
               vector=None, ef: int = 64, fusion: str = "rrf", rrf_k: int = 60,
               window: int | None = None, weights: tuple[float, float] = (1.0, 1.0),
               filters: dict | None = None, sort=None) -> list[Hit]:
        """Text-only, vector-only, hybrid, or filter-only search (see _search for the
        parameters). Identical requests are served from an LRU request cache that
        is cleared by any write, delete, merge or search-analyzer change; only
        successful results are cached, and callers get their own Hit objects."""
        key = (self._request_key(query, k, operator, vector, ef, fusion, rrf_k, window,
                                 weights, filters, sort) if self.cache_requests > 0 else None)
        if key is not None:
            hit = self._rcache.get(key)
            if hit is not None:
                self._rcache.move_to_end(key)
                self._cstats["request_hits"] += 1
                return [Hit(h.id, h.score, h.source, dict(h.parts)) for h in hit]
            self._cstats["request_misses"] += 1
        hits = self._search(query, k, operator, vector, ef, fusion, rrf_k, window,
                            weights, filters, sort)
        if key is not None:
            self._rcache[key] = [Hit(h.id, h.score, h.source, dict(h.parts)) for h in hits]
            while len(self._rcache) > self.cache_requests:
                self._rcache.popitem(last=False)
        return hits

    def _search(self, query, k, operator, vector, ef, fusion, rrf_k, window, weights,
                filters, sort, stats=None, fuse=True):
        """Text-only, vector-only, hybrid (both given), or filter-only.

        fusion="rrf":      score = sum_i w_i / (rrf_k + rank_i)  (rank-based; no
                           score normalization needed, robust default)
        fusion="weighted": min-max normalize each list, then w_text*t + w_vec*v
        `window` = how deep each retriever goes before fusing (default max(100,k)).
        filters={"price": {"gte": 10, "lt": 50}, "brand": ["a", "b"]} (doc-values
        fields, AND-combined, applied inside every retriever).
        sort=["price:asc", "_score"] works for text-only and filter-only queries;
        missing values sort last.
        """
        has_text = bool(query and query.strip())
        filt = self._compile_filters(filters)
        sort_spec = self._parse_sort(sort)
        if not has_text and vector is None and filt is None and not sort_spec:
            raise ValueError("provide a query, a vector, filters, or sort")
        if fusion not in ("rrf", "weighted"):
            raise ValueError("fusion must be 'rrf' or 'weighted'")
        if sort_spec and vector is not None:
            raise ValueError("sort is only supported for text-only and filter-only queries")
        if vector is not None and not self.vec_cfg:
            raise ValueError("vector search is not enabled (set vector_dim)")
        if vector is not None and len(vector) != self.vec_cfg["dim"]:
            raise ValueError(f"expected vector of dim {self.vec_cfg['dim']}, got {len(vector)}")
        segs = self._searchable()
        if has_text:
            self._parse_query(query)         # surface bad query syntax even on an empty index
        if not segs or k <= 0:
            return []
        fkey = self._filter_key(filt) if filt else None
        masks = {id(s): self._mask_cached(s, filt, fkey) for s in segs} if filt else {}
        if vector is None and not has_text:
            return self._match_all(segs, masks, k, sort_spec)
        if vector is None:
            return self._text_search(segs, masks, query, k, operator, sort_spec, stats)
        if not has_text:
            return self._vector_search(segs, masks, vector, k, ef)
        window = max(window or 100, k)
        text_hits = self._text_search(segs, masks, query, window, operator, None, stats)
        vec_hits = self._vector_search(segs, masks, vector, window, ef)
        if not fuse:                                 # distributed: the coordinator fuses the merged lists
            return {"text": text_hits, "vector": vec_hits}
        return self._fuse(text_hits, vec_hits, k, fusion, rrf_k, weights)

    def _match_all(self, segs, masks, k, sort_spec) -> list[Hit]:
        cands = []
        for seg in segs:
            mask = masks.get(id(seg))
            for l in range(seg.num_docs):
                if l in seg.deleted or (mask is not None and not mask[l]):
                    continue
                cands.append((0.0, seg, l))
        if sort_spec:
            return self._sorted_hits(cands, k, sort_spec, None)
        cands.sort(key=lambda c: (c[1].seg_id, c[2]))
        return [Hit(seg.ext_ids[l], 0.0, seg.sources[l]) for _, seg, l in cands[:k]]

    def _vector_search(self, segs, masks, vector, k: int, ef: int) -> list[Hit]:
        cands = []
        for seg in segs:
            if seg.vec is None or not seg.vec.id2node:
                continue
            mask = masks.get(id(seg))
            if mask is None:
                res = seg.vec.search(vector, k, ef=ef)
            else:
                allowed = [l for l in seg.vec.id2node if mask[l]]
                if len(allowed) <= 512 or len(allowed) < 0.05 * len(seg.vec.id2node):
                    # very selective filter: graph traversal would wander; scan the survivors
                    res = seg.vec.exact_search(vector, k, only=allowed)
                else:
                    res = seg.vec.search(vector, k, ef=ef, accept=lambda l, m=mask: bool(m[l]))
            for local, s in res:
                cands.append((s, seg, local))
        best = heapq.nlargest(k, cands, key=lambda c: (c[0], -c[1].seg_id, -c[2]))
        return [Hit(seg.ext_ids[l], s, seg.sources[l], {"vector": s}) for s, seg, l in best]

    @staticmethod
    def _fuse(text_hits, vec_hits, k, fusion, rrf_k, weights) -> list[Hit]:
        wt, wv = weights
        scores: dict = {}
        parts: dict = {}
        src: dict = {}
        lists = ((text_hits, wt, "bm25"), (vec_hits, wv, "vector"))
        for hits, w, name in lists:
            if fusion == "weighted" and hits:
                lo, hi = min(h.score for h in hits), max(h.score for h in hits)
            for rank, h in enumerate(hits, 1):
                if fusion == "rrf":
                    contrib = w / (rrf_k + rank)
                else:
                    contrib = w * ((h.score - lo) / (hi - lo) if hi > lo else 1.0)
                scores[h.id] = scores.get(h.id, 0.0) + contrib
                p = parts.setdefault(h.id, {})
                p[name], p[name + "_rank"] = h.score, rank
                src[h.id] = h.source
        ranked = sorted(scores, key=lambda i: -scores[i])[:k]
        return [Hit(i, scores[i], src[i], parts[i]) for i in ranked]

    @staticmethod
    def _group_by_position(tokens):
        """[(position, (alt terms...)), ...]. Tokens sharing a position are
        alternatives (synonyms): a doc matches the group if it has ANY of them."""
        by_pos: dict[int, list[str]] = {}
        for t, p in tokens:
            by_pos.setdefault(p, []).append(t)
        return [(p, tuple(dict.fromkeys(ts))) for p, ts in sorted(by_pos.items())]

    def _parse_query(self, query: str):
        """-> (groups, phrases). A group is ("t", alts) | ("prefix", p) |
        ("wild", pat) | ("fuzzy", term, dist); pattern groups are expanded
        per segment against that field's term dictionary."""
        rest = _PHRASE_RE.sub(" ", query)
        normal, special = [], []
        for raw in rest.split():
            if "*" in raw or "?" in raw:
                pat = fold_ascii(raw.lower())
                if all(c in "*?" for c in pat):
                    raise ValueError(f"pattern '{raw}' needs at least one literal character")
                lit_end = next(i for i, c in enumerate(pat) if c in "*?")
                if pat[-1] == "*" and lit_end == len(pat) - 1:
                    special.append(("prefix", pat[:-1]))
                else:
                    special.append(("wild", pat))
                continue
            m = _FUZZY_RE.match(raw)
            if m:
                term = fold_ascii(m.group(1).lower())
                d = int(m.group(2)) if m.group(2) else auto_distance(len(term))
                special.append(("fuzzy", term, d) if d > 0 else ("t", (term,)))
            else:
                normal.append(raw)
        an = self.search_analyzer
        groups = [("t", g) for _, g in self._group_by_position(an.analyze(" ".join(normal)))]
        groups = list(dict.fromkeys(groups + special))
        phrases = []
        for ptxt in _PHRASE_RE.findall(query):
            pg = self._group_by_position(an.analyze(ptxt))
            if pg:
                base = pg[0][0]
                phrases.append([(p - base, alts) for p, alts in pg])
        return groups, phrases

    def _resolve(self, seg: Segment, field: str, g):
        """-> (alternative terms, per-term weight dict or None) for one group."""
        kind = g[0]
        if kind == "t":
            return g[1], None
        td = seg.term_dict(field)
        fst = seg.term_fst(field)                   # None unless this segment was written with an FST
        if kind == "prefix":                        # a range scan of the block dictionary beats walking the automaton
            return tuple(prefix_terms(td, g[1], self.max_expansions)), None
        if kind == "wild":
            pat = g[1]
            rfst = seg.term_fst(field, True) if pat[:1] == "*" else None
            if rfst is not None and _literal_suffix_len(pat) >= 3:     # selective *suffix: walk the reversed automaton
                return tuple(rfst_wildcard(rfst, pat, self.max_expansions)), None
            if fst is not None and pat[:1] == "?":  # no literal prefix to seek to, but the automaton still prunes
                return tuple(fst.wildcard(pat, self.max_expansions)), None
            return tuple(wildcard_terms(td, pat, self.max_expansions)), None
        _, term, d = g
        found = fst.fuzzy(term, d, 0, 50) if fst is not None else fuzzy_terms(td, term, d, limit=50)
        w = {t: max(0.1, 1 - dist / max(1, min(len(t), len(term)))) for t, dist in found}
        return tuple(t for t, _ in found), w

    def _text_search(self, segs, masks, query: str, k: int, operator: str,
                     sort_spec, stats_override=None) -> list[Hit]:
        groups, phrases = self._parse_query(query)
        stats = _Stats(segs, self.fields, stats_override)
        cands = []  # (score, segment, local_id)
        for seg in segs:
            mask = masks.get(id(seg))
            top, total = None, None
            if self.use_wand and not phrases:
                if operator == "or" and not sort_spec:
                    top = self._wand_segment(seg, groups, stats, mask, k)     # pruned top-K
                elif operator == "and":
                    total = self._and_segment(seg, groups, stats, mask)       # skip-based leapfrog
            if top is None and total is None:
                total = {}
                for f in self.fields:
                    for local, s in self._score_field(seg, f, groups, phrases, operator, stats, mask).items():
                        total[local] = total.get(local, 0.0) + self.boosts[f] * s
            if top is not None:
                cands.extend((s, seg, local) for local, s in top)
            elif sort_spec:                        # need every match, not just the top-K by score
                cands.extend((s, seg, l) for l, s in total.items())
            else:
                for local, s in top_k(total, k):   # per-segment top-K
                    cands.append((s, seg, local))
        if sort_spec:
            return self._sorted_hits(cands, k, sort_spec, "bm25")
        best = heapq.nlargest(k, cands, key=lambda c: (c[0], -c[1].seg_id, -c[2]))
        return [Hit(seg.ext_ids[l], s, seg.sources[l], {"bm25": s}) for s, seg, l in best]

    def _units(self, seg: Segment, groups, stats):
        """{field: ([GroupScorer...], some_group_has_no_postings)} - cursors over this
        segment's skip-structured postings, one scorer per (field, query group)."""
        out = {}
        for f in self.fields:
            norms, avgdl, n = seg.norms(f), stats.avgdl[f], stats.n
            units, missing = [], False
            for g in groups:
                alts, weights = self._resolve(seg, f, g)
                scorers = []
                for t in alts:
                    tp = seg.postings_view(f, t)
                    if tp is None:
                        continue
                    scorers.append(TermScorer(PostingsCursor(tp), idf(n, stats.df(f, t)),
                                              weights[t] if weights else 1.0,
                                              norms, avgdl, self.k1, self.b))
                if scorers:
                    units.append(GroupScorer(scorers, self.boosts[f]))
                else:
                    missing = True
            out[f] = (units, missing)
        return out

    @staticmethod
    def _accept(seg: Segment, mask):
        deleted = seg.deleted
        if mask is None and not deleted:
            return lambda d: True
        return lambda d: d not in deleted and (mask is None or bool(mask[d]))

    def _wand_segment(self, seg, groups, stats, mask, k):
        """OR query -> exact top-k via block-max WAND over every (field, group)."""
        units = [u for us, _ in self._units(seg, groups, stats).values() for u in us]
        if not units:
            return []
        if sum(u.cost for u in units) < self.wand_min_postings_per_k * k:
            return None                      # short lists: exhaustive scoring is cheaper
        return wand_topk(units, k, self._accept(seg, mask))

    def _and_segment(self, seg, groups, stats, mask) -> dict[int, float]:
        """AND is evaluated per field (a doc must satisfy every group within one
        field), then field scores add up, same as the exhaustive path."""
        total: dict[int, float] = {}
        accept = self._accept(seg, mask)
        per_field = self._units(seg, groups, stats)
        if sum(u.cost for us, _ in per_field.values() for u in us) < self.skip_min_postings:
            return None                      # short lists: nothing worth skipping
        for units, missing in per_field.values():
            if missing or not units:
                continue
            for d, s in conjunction(units, accept).items():
                total[d] = total.get(d, 0.0) + s
        return total

    def _candidates(self, seg: Segment, field, groups, phrases, operator, mask=None):
        """Docs of this segment matching the query in one field (no scoring).
        -> (candidate set, resolved groups, posting lists by term, phrase hits)"""
        resolved = [self._resolve(seg, field, g) for g in groups]
        plists: dict[str, list] = {}
        for alts, _ in resolved:
            for t in alts:
                if t not in plists:
                    plists[t] = seg.live_postings(field, t)
        group_docs = [_union([[p.doc_id for p in plists[t]] for t in alts]) for alts, _ in resolved]

        required: list[list[int]] = []
        phrase_hits = []
        for pg in phrases:
            hits = self._phrase_matches(seg, field, pg)      # {local: count}
            phrase_hits.append((pg, hits))
            required.append(sorted(hits))
        if operator == "and":
            required.extend(group_docs)          # every group needs >= 1 of its alternatives
        candidates = set(_intersect_all(required)) if required else set(_union(group_docs))
        if mask is not None:
            candidates = {d for d in candidates if mask[d]}
        return candidates, resolved, plists, phrase_hits


    def _score_field(self, seg: Segment, field, groups, phrases, operator, stats,
                     mask=None) -> dict[int, float]:
        norms = seg.norms(field)
        n, avgdl = stats.n, stats.avgdl[field]
        candidates, resolved, plists, phrase_hits = self._candidates(
            seg, field, groups, phrases, operator, mask)
        if not candidates:
            return {}

        scores: dict[int, float] = {}
        for alts, weights in resolved:
            best: dict[int, float] = {}          # per group: best alternative (no double counting)
            for t in alts:
                w = idf(n, stats.df(field, t))
                wt = weights[t] if weights else 1.0
                for p in plists[t]:
                    if p.doc_id in candidates:
                        sc = wt * bm25(p.freq, norms[p.doc_id], avgdl, w, self.k1, self.b)
                        if sc > best.get(p.doc_id, 0.0):
                            best[p.doc_id] = sc
            for d, sc in best.items():
                scores[d] = scores.get(d, 0.0) + sc
        for pg, hits in phrase_hits:
            w = sum(max(idf(n, stats.df(field, t)) for t in alts) for _, alts in pg)
            for local, cnt in hits.items():
                if local in candidates:
                    scores[local] = scores.get(local, 0.0) + bm25(
                        cnt, norms[local], avgdl, w, self.k1, self.b)
        return {d: scores.get(d, 0.0) for d in candidates}

    @staticmethod
    def _phrase_matches(seg: Segment, field: str, pgroups) -> dict[int, int]:
        """pgroups = [(offset, alts), ...]; each offset may match any of its alts."""
        pos_by_term: dict[str, dict[int, set[int]]] = {}
        for _, alts in pgroups:
            for t in alts:
                if t not in pos_by_term:
                    pos_by_term[t] = {p.doc_id: set(p.positions)
                                      for p in seg.live_postings(field, t, positions=True)}
        doc_lists = [_union([sorted(pos_by_term[t]) for t in alts]) for _, alts in pgroups]
        out = {}
        for d in _intersect_all(doc_lists):
            starts: set[int] = set()
            for t in pgroups[0][1]:
                starts |= pos_by_term[t].get(d, set())
            cnt = sum(
                1 for st in starts
                if all(any((st + off) in pos_by_term[t].get(d, ()) for t in alts)
                       for off, alts in pgroups)
            )
            if cnt:
                out[d] = cnt
        return out

    # ================= aggregations =================
    def _matching_docs(self, seg: Segment, has_text, groups, phrases, operator, mask) -> np.ndarray:
        """Sorted local ids of live docs matching the text query and filters (any
        field may satisfy the query, exactly as in search; no scoring)."""
        live = np.ones(seg.num_docs, dtype=bool)
        if seg.deleted:
            live[np.fromiter(seg.deleted, dtype=np.int64, count=len(seg.deleted))] = False
        if has_text:
            hit = np.zeros(seg.num_docs, dtype=bool)
            for f in self.fields:
                cands = self._candidates(seg, f, groups, phrases, operator, None)[0]
                if cands:
                    hit[np.fromiter(cands, dtype=np.int64, count=len(cands))] = True
            live &= hit
        if mask is not None:
            live &= mask
        return np.flatnonzero(live)

    def _aggregate_partials(self, plan, query, filters, operator) -> dict:
        filt = self._compile_filters(filters)
        has_text = bool(query and query.strip())
        groups, phrases = self._parse_query(query) if has_text else ([], [])
        fkey = self._filter_key(filt) if filt else None
        partials: dict[str, list] = {name: [] for name in plan}
        for seg in self._searchable():
            mask = self._mask_cached(seg, filt, fkey) if filt else None
            docs = self._matching_docs(seg, has_text, groups, phrases, operator, mask)
            for name, agg in plan.items():
                partials[name].append(agg.collect(seg, docs))
        return {name: agg.merge(partials[name]) for name, agg in plan.items()}

    @_locked
    def aggregate(self, aggs: dict, query: str | None = None, filters: dict | None = None,
                  operator: str = "or") -> dict:
        """Run aggregations over the docs matching `query` + `filters` (or all docs).

        Each segment produces a partial result; partials are merged and only then
        finalized, so the answer doesn't depend on how docs are split across
        segments (or shards). Fields must be declared in doc_values."""
        plan = parse_aggs(aggs, self.dv_schema, self.max_buckets)
        merged = self._aggregate_partials(plan, query, filters, operator)
        return finalize_all(plan, merged)

    @_locked
    def agg_phase(self, aggs: dict, query: str | None = None, filters: dict | None = None,
                  operator: str = "or") -> dict:
        """Shard side of a distributed aggregation: merged-but-unfinalized partials, in wire form."""
        plan = parse_aggs(aggs, self.dv_schema, self.max_buckets)
        merged = self._aggregate_partials(plan, query, filters, operator)
        return {name: agg.to_wire(merged[name]) for name, agg in plan.items()}

    @_locked
    def search_with_aggs(self, aggs: dict, query: str | None = None, k: int = 10,
                         operator: str = "or", vector=None, filters: dict | None = None,
                         sort=None, **search_kwargs) -> tuple[list[Hit], dict]:
        """Top-k hits + aggregations over ALL matches, from one consistent snapshot.
        With no query/filters/sort, hits are the first k docs (match-all)."""
        if vector is not None:
            raise ValueError("aggregations are not supported together with a vector query")
        parse_aggs(aggs, self.dv_schema, self.max_buckets)       # fail fast, before any work
        has_query = bool(query and query.strip()) or bool(filters) or bool(sort)
        if k <= 0:
            hits = []
        elif has_query:
            hits = self.search(query, k=k, operator=operator, filters=filters, sort=sort, **search_kwargs)
        else:
            hits = self._match_all(self._searchable(), {}, k, None)
        return hits, self.aggregate(aggs, query, filters, operator)

    # ================= replication primitives =================
    def _load_term(self) -> None:
        p = os.path.join(self.path, "term.json")
        if os.path.exists(p):
            with open(p) as f:
                self.primary_term = json.load(f)["term"]

    def _set_term(self, term: int) -> None:
        self.primary_term = term
        if self.path:                            # eagerly: a restart must not forget it was promoted
            _write_json(os.path.join(self.path, "term.json"), {"term": term})

    @_locked
    def set_primary_term(self, term: int) -> None:
        if term <= self.primary_term:
            raise StaleTerm(f"term {term} is not newer than the current term {self.primary_term}")
        self._set_term(term)

    @_locked
    def seq_state(self) -> dict:
        return {"seq": self._seq, "term": self.primary_term, "last_term": self._last_term,
                "oldest": self._history[0]["seq"] if self._history else None}

    @_locked
    def term_at(self, seq: int):
        """Term of the op numbered `seq`, or None if it is no longer retained."""
        if seq == 0:
            return 0
        if seq == self._seq:
            return self._last_term
        h = self._history
        if h and h[0]["seq"] <= seq <= h[-1]["seq"]:
            return h[seq - h[0]["seq"]]["term"]
        return None

    @_locked
    def ops_since(self, seq: int, limit: int = 5000) -> list[dict]:
        """Ops numbered > seq, in order. HistoryTrimmed if the window no longer reaches back that far."""
        if seq >= self._seq:
            return []
        if not self._history or self._history[0]["seq"] > seq + 1:
            raise HistoryTrimmed(f"ops after {seq} are no longer retained (oldest kept: "
                                 f"{self._history[0]['seq'] if self._history else None})")
        return [e for e in self._history if e["seq"] > seq][:limit]

    @_locked
    def apply_ops(self, ops: list[dict]) -> dict:
        """Replica side: apply the primary's ops IN ORDER. Duplicates are skipped (idempotent), a gap stops
        the batch and reports where this copy is, and ops from a deposed primary are refused."""
        for entry in ops:
            seq, term = entry["seq"], entry["term"]
            if seq <= self._seq:
                continue                         # already applied: a re-delivery is harmless whatever its term
            if term < self.primary_term:
                raise StaleTerm(f"op from term {term}, this copy is at term {self.primary_term}")
            if seq != self._seq + 1:
                return {"seq": self._seq, "gap": True}
            if term > self.primary_term:
                self._set_term(term)             # a newer primary exists: adopt its term
            op = {k: v for k, v in entry.items() if k not in ("seq", "term")}
            if op["op"] == "index":
                self.validate_doc(op["doc"])
                self._record(op, seq, term)
                self._apply_index(op["doc"])
            else:
                self._record(op, seq, term)
                self._apply_delete(op["id"])
        return {"seq": self._seq, "gap": False}

    @_locked
    def index_seq(self, doc: dict) -> tuple[bool, int]:
        created = self.index(doc)
        return created, self._seq

    @_locked
    def delete_seq(self, ext_id) -> tuple[bool, int | None]:
        deleted = self.delete(ext_id)
        return deleted, (self._seq if deleted else None)

    @_locked
    def index_many_seq(self, docs: list[dict]) -> tuple[int, int, int]:
        created, updated = self.index_many(docs)
        return created, updated, self._seq

    # ---- full-copy recovery (when a copy can't be caught up from the op log) ----
    @_locked
    def all_ids(self) -> list:
        return list(self._ext2loc)

    @_locked
    def export_docs(self, ids: list) -> list[dict]:
        """Complete docs (source + embedding) for the ids that exist."""
        out = []
        for i in ids:
            loc = self._ext2loc.get(i)
            if loc is None:
                continue
            seg, local = loc
            doc = dict(seg.sources[local])
            if self.vec_cfg and seg.vec is not None:
                node = seg.vec.id2node.get(local)
                if node is not None:
                    doc[self.vector_field] = seg.vec.vector_at(node).tolist()
            out.append(doc)
        return out

    @_locked
    def reset(self) -> None:
        """Throw away all data (keeps the term). Used before loading a snapshot from the primary."""
        for s in [*self.segments, self._buffer, *self._obsolete]:
            s.close()
        if self.path:
            if self._tlog is not None:
                self._tlog.close()
                self._tlog = None
            for name in os.listdir(self.path):
                if name == "manifest.json" or name.startswith("seg_") or name == "translog.jsonl":
                    os.remove(os.path.join(self.path, name))
        self.segments, self._obsolete, self._ext2loc = [], [], {}
        self._next_seg_id = 0
        self._buffer = self._new_buffer()
        self._seq = self._committed_seq = self._last_term = 0
        self._history.clear()
        self._rcache.clear()
        if self.path:
            open(self._tlog_path, "w").close()
            self._tlog = open(self._tlog_path, "a")

    @_locked
    def load_docs(self, docs: list[dict]) -> None:
        """Snapshot loading: index without logging (the snapshot's position is set by finish_snapshot)."""
        for d in docs:
            self.validate_doc(d)
            self._apply_index(d)

    @_locked
    def finish_snapshot(self, seq: int, last_term: int, term: int) -> None:
        self._seq, self._last_term = seq, last_term
        self._history.clear()
        if term > self.primary_term:
            self._set_term(term)
        if self.path:
            self.commit()                        # make the loaded snapshot durable at that position

    # ================= distributed search phases (called by a coordinator) =================
    @_locked
    def collect_stats(self, query: str | None, operator: str = "or") -> dict:
        """DFS phase: this shard's contribution to index-wide BM25 stats for `query`:
        live doc count, per-field total length, and doc frequency of every term the
        query will score (after prefix/wildcard/fuzzy expansion)."""
        segs = self._searchable()
        out = {"n": sum(s.live_docs for s in segs),
               "len": {f: sum(s.live_len[f] for s in segs) for f in self.fields},
               "df": {f: {} for f in self.fields}}
        if not (query and query.strip()):
            return out
        groups, phrases = self._parse_query(query)
        for f in self.fields:
            terms: set[str] = set()
            for seg in segs:
                for g in groups:
                    terms.update(self._resolve(seg, f, g)[0])
            for pg in phrases:
                for _, alts in pg:
                    terms.update(alts)
            out["df"][f] = {t: sum(s.doc_freq(f, t) for s in segs) for t in terms}
        return out

    @_locked
    def query_phase(self, query=None, k=10, operator="or", vector=None, ef=64, fusion="rrf",
                    rrf_k=60, window=None, weights=(1.0, 1.0), filters=None, sort=None,
                    stats=None) -> dict:
        """Shard side of query-then-fetch: ids + scores (+ sort values), NO sources.
        Hybrid queries return the text and vector lists separately: fusing per shard
        and then again globally would not be the same as fusing the global lists."""
        r = self._search(query, k, operator, vector, ef, fusion, rrf_k, window, tuple(weights),
                         filters, sort, stats=stats, fuse=False)
        if bool(query and query.strip()) and vector is not None and isinstance(r, list):
            r = {"text": [], "vector": []}                  # nothing to search yet
        wire = lambda hits: [{"id": h.id, "score": h.score, "parts": h.parts} for h in hits]
        return {n: wire(v) for n, v in r.items()} if isinstance(r, dict) else {"single": wire(r)}

    @_locked
    def match_all(self, k: int = 10) -> list[dict]:
        return [{"id": h.id, "score": 0.0, "parts": {}} for h in self._match_all(self._searchable(), {}, k, None)]

    @_locked
    def info(self) -> dict:
        return {"fields": list(self.fields), "doc_values": self.dv_schema, "vector": self.vec_cfg,
                "vector_field": self.vector_field, "max_buckets": self.max_buckets,
                "history_ops": self.history_ops, "live_docs": len(self._ext2loc)}

    def analyze(self, text: str, which: str = "index") -> list[dict]:
        """Debug helper (like ES _analyze): what tokens does this text become?"""
        an = self.analyzer if which == "index" else self.search_analyzer
        return [{"term": t, "position": p} for t, p in an.analyze(text)]

    @_locked
    def terms(self, field: str, prefix: str = "", limit: int = 20) -> list[tuple[str, int]]:
        """Browse the term dictionary: [(term, doc_freq)] in sorted order."""
        if field not in self.fields:
            raise ValueError(f"unknown text field '{field}'")
        acc: dict[str, int] = {}
        for seg in self._searchable():
            n = 0     # the global first `limit` terms are within each segment's first `limit`
            for t, _ in seg.term_dict(field).seek(prefix):
                if not t.startswith(prefix):
                    break
                df = seg.doc_freq(field, t)
                if df:
                    acc[t] = acc.get(t, 0) + df
                    n += 1
                    if n >= limit:
                        break
        return sorted(acc.items())[:limit]

    # ================= introspection =================
    @_locked
    def clear_caches(self) -> None:
        """Drop every cache (request results, filter masks, decoded postings)."""
        self._rcache.clear()
        for s in [*self.segments, self._buffer]:
            s._mask_cache.clear()
            s._hash_cache.clear()
            if s.disk:
                s.disk.clear_cache()

    @_locked
    def stats(self) -> dict:
        disks = [s.disk for s in self.segments if s.disk]
        return {
            "segments": [
                {"id": s.seg_id, "docs": s.num_docs, "live": s.live_docs,
                 "vectors": len(s.vec.id2node) if s.vec else 0,
                 "on_disk": s.disk is not None, "disk_bytes": s.disk_bytes()}
                for s in self.segments
            ],
            "buffer_docs": self._buffer.num_docs,
            "live_docs": len(self._ext2loc),
            "vector": self.vec_cfg,
            "doc_values": self.dv_schema,
            "cache": {
                "request": {"entries": len(self._rcache), "capacity": self.cache_requests,
                            "hits": self._cstats["request_hits"], "misses": self._cstats["request_misses"]},
                "masks": {"entries": sum(len(s._mask_cache) for s in self.segments),
                          "capacity_per_segment": self.cache_masks,
                          "hits": self._cstats["mask_hits"], "misses": self._cstats["mask_misses"]},
                "postings": {"blocks": sum(len(d._pc) for d in disks),
                             "postings_cached": sum(d._pc_weight for d in disks),
                             "capacity_per_segment": self.cache_postings,
                             "hits": sum(d.cache_hits for d in disks),
                             "misses": sum(d.cache_misses for d in disks),
                             "evictions": sum(d.cache_evictions for d in disks)},
            },
        }
