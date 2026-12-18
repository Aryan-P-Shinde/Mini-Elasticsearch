"""Binary segment format + lazy readers.

One committed segment = a family of files `seg_NNNNNN.<ext>`:
  .dict   term dictionary, per field: front-coded blocks of 32 terms + a sparse
          block index (first term of each block -> offset). Lookup = bisect the
          index (in RAM), decode ONE block. Prefix/fuzzy = ordered seek().
  .post   postings: per term, (doc_id delta, freq) varint pairs in blocks of PBLOCK
          docs; terms with more than one block start with a skip header
          (per block: last doc, byte length, max freq, min doc length)
  .pos    positions: per term, per doc, position deltas as varints
  .norms  per field, uint32 doc lengths (BM25 length normalization)
  .fdt/.fdx  stored fields: zlib-compressed chunks of 16 docs + chunk offsets
  .dv     doc values: columnar typed values (int64 / float64 / keyword ordinals)
  .meta.json  written LAST = the segment's own commit marker
All integers are little-endian. Files are mmapped; nothing is decoded until a
query touches it.
"""
import json
import mmap
import os
import zlib
from bisect import bisect_left, bisect_right
from collections import OrderedDict

import numpy as np

from .codec import common_prefix_len, get_varint, put_varint
from . import postings as pst
from .index import Posting
from .fst import FST, build as build_fst

FORMAT = 3
BLOCK = 32
CHUNK_DOCS = 16
_EXTS = ("dict", "post", "pos", "norms", "fdt", "fdx", "dv")


def seg_base(directory: str, seg_id: int) -> str:
    return os.path.join(directory, f"seg_{seg_id:06d}")


def _atomic_write(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _jd(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o)}")


# ------------------------------------------------------------------- writer
def _encode_postings(plist, doc_lens, post: bytearray, pos: bytearray, pb: int) -> None:
    """Append one term's postings (blocks + skip header if >1 block) and positions."""
    for p in plist:
        last = 0
        for x in p.positions:
            put_varint(pos, x - last)
            last = x
    blocks, prev_last = [], 0
    for b in range(0, len(plist), pb):
        chunk = plist[b:b + pb]
        body, prev = bytearray(), prev_last
        for p in chunk:
            put_varint(body, p.doc_id - prev)
            put_varint(body, p.freq)
            prev = p.doc_id
        blocks.append((chunk[-1].doc_id, bytes(body), max(p.freq for p in chunk),
                       min(doc_lens[p.doc_id] for p in chunk)))
        prev_last = chunk[-1].doc_id
    if len(plist) > pb:
        put_varint(post, len(blocks))
        prev = 0
        for last, body, mf, md in blocks:
            put_varint(post, last - prev)
            put_varint(post, len(body))
            put_varint(post, mf)
            put_varint(post, md)
            prev = last
    for _, body, _, _ in blocks:
        post += body


def write_segment(seg, directory: str) -> dict:
    """Serialize an in-memory (builder) segment. Returns the meta dict."""
    base = seg_base(directory, seg.seg_id)
    n = seg.num_docs
    pb = pst.PBLOCK
    dct, post, pos, norms = bytearray(), bytearray(), bytearray(), bytearray()
    fst_blob = bytearray()                         # optional: one FST per chosen field (see engine fst_fields)
    fst_fields = getattr(seg, "fst_fields", ())
    fst_suffix_fields = getattr(seg, "fst_suffix_fields", ())     # also an FST over the REVERSED terms (for *suffix)
    term_meta, total_len = {}, {}

    for f in seg.fields:
        idx = seg.indexes[f]
        items = sorted(idx.postings.items())
        start = len(dct)
        index_entries = []
        for b in range(0, len(items), BLOCK):
            chunk = items[b:b + BLOCK]
            index_entries.append((chunk[0][0].encode(), len(dct) - start))
            post_base, pos_base = len(post), len(pos)
            entries = []
            for term, plist in chunk:
                p0, q0 = len(post), len(pos)
                _encode_postings(plist, idx.doc_lens, post, pos, pb)
                entries.append((term.encode(), len(plist), len(post) - p0, len(pos) - q0))
            put_varint(dct, len(chunk))
            put_varint(dct, post_base)
            put_varint(dct, pos_base)
            prev_t = b""
            for tb, df, plen, qlen in entries:
                shared = common_prefix_len(prev_t, tb)       # front coding
                put_varint(dct, shared)
                put_varint(dct, len(tb) - shared)
                dct += tb[shared:]
                put_varint(dct, df)
                put_varint(dct, plen)
                put_varint(dct, qlen)
                prev_t = tb
        index_off = len(dct)
        for tb, rel in index_entries:
            put_varint(dct, len(tb))
            dct += tb
            put_varint(dct, rel)
        term_meta[f] = {"off": start, "index_off": index_off,
                        "n_blocks": len(index_entries), "n_terms": len(items)}
        if f in fst_fields and items:
            blob = build_fst((t for t, _ in items), compress=True)
            term_meta[f]["fst"] = {"off": len(fst_blob), "len": len(blob)}
            fst_blob += blob
        if f in fst_suffix_fields and items:
            blob = build_fst(sorted(t[::-1] for t, _ in items), compress=True)
            term_meta[f]["fst_rev"] = {"off": len(fst_blob), "len": len(blob)}
            fst_blob += blob
        norms += np.asarray(idx.doc_lens, dtype="<u4").tobytes()
        total_len[f] = int(sum(idx.doc_lens))

    fdt, offs = bytearray(), [0]
    for i in range(0, n, CHUNK_DOCS):
        docs = [seg.sources[j] for j in range(i, min(i + CHUNK_DOCS, n))]
        fdt += zlib.compress(json.dumps(docs, default=_jd).encode(), 6)
        offs.append(len(fdt))
    fdx = np.asarray(offs, dtype="<u8").tobytes()

    dv, dv_meta = bytearray(), {}
    for f, typ in seg.dv_schema.items():
        vals = seg._dv[f]
        if typ == "keyword":
            uniq = sorted({v for v in vals if v is not None})
            rank = {t: i for i, t in enumerate(uniq)}
            terms_off = len(dv)
            put_varint(dv, len(uniq))
            for t in uniq:
                tb = t.encode()
                put_varint(dv, len(tb))
                dv += tb
            ords_off = len(dv)
            dv += np.asarray([rank[v] if v is not None else -1 for v in vals], dtype="<i4").tobytes()
            dv_meta[f] = {"type": typ, "n": n, "terms_off": terms_off, "ords_off": ords_off}
        else:
            present_off = len(dv)
            dv += bytes(1 if v is not None else 0 for v in vals)
            values_off = len(dv)
            dt = "<f8" if typ == "float" else "<i8"     # int and date are int64
            dv += np.asarray([v if v is not None else 0 for v in vals], dtype=dt).tobytes()
            dv_meta[f] = {"type": typ, "n": n, "present_off": present_off, "values_off": values_off}

    blobs = {"dict": dct, "post": post, "pos": pos, "norms": norms,
             "fdt": fdt, "fdx": fdx, "dv": dv}
    if fst_blob:
        blobs["fst"] = fst_blob
    for ext, data in blobs.items():
        _atomic_write(f"{base}.{ext}", bytes(data))
    meta = {
        "format": FORMAT, "pblock": pb, "seg_id": seg.seg_id, "num_docs": n,
        "fields": list(seg.fields), "ext_ids": seg.ext_ids,
        "dv_schema": seg.dv_schema, "terms": term_meta,
        "total_len": total_len, "dv": dv_meta,
        "sizes": {k: len(v) for k, v in blobs.items()},
    }
    _atomic_write(base + ".meta.json", json.dumps(meta, default=_jd).encode())
    return meta


# ------------------------------------------------------------------- readers
def _open_map(path: str):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return b""
    with open(path, "rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)


class DiskTermDict:
    """Block-structured term dictionary for one field."""

    def __init__(self, buf, meta: dict):
        self.buf = buf
        self.start = meta["off"]
        self.n_terms = meta["n_terms"]
        pos = meta["index_off"]
        self.firsts: list[str] = []
        self.offs: list[int] = []
        for _ in range(meta["n_blocks"]):
            ln, pos = get_varint(buf, pos)
            self.firsts.append(bytes(buf[pos:pos + ln]).decode())
            pos += ln
            off, pos = get_varint(buf, pos)
            self.offs.append(off)
        self._cache: dict[int, tuple[list, list]] = {}

    def _block(self, i: int):
        hit = self._cache.get(i)
        if hit is not None:
            return hit
        buf = self.buf
        pos = self.start + self.offs[i]
        n, pos = get_varint(buf, pos)
        pbase, pos = get_varint(buf, pos)
        qbase, pos = get_varint(buf, pos)
        entries, terms, prev = [], [], b""
        for _ in range(n):
            shared, pos = get_varint(buf, pos)
            slen, pos = get_varint(buf, pos)
            tb = prev[:shared] + bytes(buf[pos:pos + slen])
            pos += slen
            df, pos = get_varint(buf, pos)
            plen, pos = get_varint(buf, pos)
            qlen, pos = get_varint(buf, pos)
            t = tb.decode()
            terms.append(t)
            entries.append((t, df, pbase, plen, qbase, qlen))
            pbase += plen
            qbase += qlen
            prev = tb
        if len(self._cache) >= 64:
            self._cache.clear()
        self._cache[i] = (entries, terms)
        return entries, terms

    def lookup(self, term: str):
        """(term, df, post_off, post_len, pos_off, pos_len) or None."""
        if not self.firsts:
            return None
        i = bisect_right(self.firsts, term) - 1
        if i < 0:
            return None
        entries, terms = self._block(i)
        j = bisect_left(terms, term)
        if j < len(terms) and terms[j] == term:
            return entries[j]
        return None

    def seek(self, term: str = ""):
        """Yield (term, df) for every term >= `term`, in sorted order."""
        if not self.firsts:
            return
        i = max(bisect_right(self.firsts, term) - 1, 0)
        first = True
        while i < len(self.firsts):
            entries, terms = self._block(i)
            j = bisect_left(terms, term) if first else 0
            first = False
            for k in range(j, len(entries)):
                e = entries[k]
                yield e[0], e[1]
            i += 1

    def __len__(self) -> int:
        return self.n_terms


class StoredFields:
    """Lazy list-like view of the stored docs (decompresses one chunk on demand)."""

    def __init__(self, fdt, offsets: list[int], n: int):
        self.fdt, self.offsets, self.n = fdt, offsets, n
        self._cache: dict[int, list] = {}

    def __len__(self) -> int:
        return self.n

    def _chunk(self, c: int) -> list:
        hit = self._cache.get(c)
        if hit is None:
            raw = zlib.decompress(bytes(self.fdt[self.offsets[c]:self.offsets[c + 1]]))
            hit = json.loads(raw)
            if len(self._cache) >= 8:
                self._cache.clear()
            self._cache[c] = hit
        return hit

    def __getitem__(self, i: int) -> dict:
        if i < 0:
            i += self.n
        if not 0 <= i < self.n:
            raise IndexError(i)
        return self._chunk(i // CHUNK_DOCS)[i % CHUNK_DOCS]

    def __iter__(self):
        for i in range(self.n):
            yield self[i]


class DiskTermPostings:
    """Skip-structured view of one term's postings (protocol in postings.py).
    Blocks are decoded on demand and go through the segment's LRU cache."""

    def __init__(self, seg: "DiskSegment", field: str, term: str, entry: tuple):
        self.seg, self.field, self.term, self.entry = seg, field, term, entry
        _, df, poff, plen, _, _ = entry
        self.df = df
        pb = seg.pblock
        if df <= pb:
            self.n_blocks = 1
            self._starts, self._lens, self._counts = [poff], [plen], [df]
            docs, freqs = self.block(0)
            norms = seg.norms(field)
            self.last = [docs[-1]]
            self.maxf = [max(freqs)]
            self.mindl = [min(norms[d] for d in docs)]
            return
        est = -(-df // pb)
        head = bytes(seg._maps["post"][poff:poff + min(plen, 40 * est + 16)])
        nb, p = get_varint(head, 0)
        self.n_blocks = nb
        self.last, self.maxf, self.mindl, self._lens = [], [], [], []
        prev = 0
        for _ in range(nb):
            d, p = get_varint(head, p)
            ln, p = get_varint(head, p)
            mf, p = get_varint(head, p)
            md, p = get_varint(head, p)
            prev += d
            self.last.append(prev)
            self._lens.append(ln)
            self.maxf.append(mf)
            self.mindl.append(md)
        off = poff + p
        self._starts = []
        for ln in self._lens:
            self._starts.append(off)
            off += ln
        self._counts = [pb] * (nb - 1) + [df - pb * (nb - 1)]

    def block(self, i: int):
        def load():
            data = bytes(self.seg._maps["post"][self._starts[i]:self._starts[i] + self._lens[i]])
            doc = self.last[i - 1] if i else 0
            docs, freqs, p = [], [], 0
            for _ in range(self._counts[i]):
                d, p = get_varint(data, p)
                f, p = get_varint(data, p)
                doc += d
                docs.append(doc)
                freqs.append(f)
            return docs, freqs
        return self.seg._cached((self.field, self.term, i), load)


class DiskSegment:
    def __init__(self, directory: str, seg_id: int, cache_cap: int = 200_000):
        self.base = seg_base(directory, seg_id)
        with open(self.base + ".meta.json") as f:
            self.meta = json.load(f)
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"segment {seg_id} has storage format {self.meta.get('format')}, "
                             f"expected {FORMAT}: reindex")
        self.n = self.meta["num_docs"]
        self.pblock = self.meta["pblock"]
        self._pc: OrderedDict = OrderedDict()      # decoded postings blocks (LRU)
        self._pc_weight = 0
        self.cache_cap = cache_cap
        self.cache_hits = self.cache_misses = self.cache_evictions = 0
        self._maps = {e: _open_map(f"{self.base}.{e}")
                      for e in ("dict", "post", "pos", "norms", "fdt", "dv", "fst")}
        with open(self.base + ".fdx", "rb") as f:
            offs = np.frombuffer(f.read(), dtype="<u8").tolist()
        self.stored = StoredFields(self._maps["fdt"], offs, self.n)
        self._tds: dict[str, DiskTermDict] = {}
        self._fsts: dict[str, FST] = {}
        self._norms: dict[str, list[int]] = {}
        self._dv: dict[str, tuple] = {}

    def term_dict(self, field: str) -> DiskTermDict:
        td = self._tds.get(field)
        if td is None:
            td = self._tds[field] = DiskTermDict(self._maps["dict"], self.meta["terms"][field])
        return td

    def fst(self, field: str, reverse: bool = False):
        """The field's FST (or, reverse=True, the FST over its reversed terms) if this segment was written with one
        (engine fst_fields / fst_suffix_fields), else None. Inflated on first use and then kept."""
        key = field + "\0rev" if reverse else field
        f = self._fsts.get(key)
        if f is None:
            m = self.meta["terms"].get(field, {}).get("fst_rev" if reverse else "fst")
            if m is None or not len(self._maps["fst"]):
                return None
            f = self._fsts[key] = FST(memoryview(self._maps["fst"])[m["off"]:m["off"] + m["len"]])
        return f

    def norms(self, field: str) -> list[int]:
        arr = self._norms.get(field)
        if arr is None:
            i = self.meta["fields"].index(field)
            data = bytes(self._maps["norms"][i * 4 * self.n:(i + 1) * 4 * self.n])
            arr = self._norms[field] = np.frombuffer(data, dtype="<u4").tolist()
        return arr

    def _cached(self, key, loader):
        hit = self._pc.get(key)
        if hit is not None:
            self._pc.move_to_end(key)
            self.cache_hits += 1
            return hit
        self.cache_misses += 1
        val = loader()
        if self.cache_cap > 0:
            self._pc[key] = val
            self._pc_weight += len(val[0])
            while self._pc_weight > self.cache_cap and len(self._pc) > 1:
                _, old = self._pc.popitem(last=False)
                self._pc_weight -= len(old[0])
                self.cache_evictions += 1
        return val

    def term_postings(self, field: str, term: str):
        e = self.term_dict(field).lookup(term)
        return None if e is None else DiskTermPostings(self, field, term, e)

    def clear_cache(self) -> None:
        self._pc.clear()
        self._pc_weight = 0

    def postings(self, field: str, term: str, positions: bool = False) -> list[Posting]:
        """Full decode of a term's postings (all blocks)."""
        tp = self.term_postings(field, term)
        if tp is None:
            return []
        docs, freqs = [], []
        for i in range(tp.n_blocks):
            d, f = tp.block(i)
            docs += d
            freqs += f
        if not positions:
            return [Posting(d, f, None) for d, f in zip(docs, freqs)]
        _, _, _, _, qoff, qlen = tp.entry
        pdata = bytes(self._maps["pos"][qoff:qoff + qlen])
        out, q = [], 0
        for d, freq in zip(docs, freqs):
            ps, last = [], 0
            for _ in range(freq):
                delta, q = get_varint(pdata, q)
                last += delta
                ps.append(last)
            out.append(Posting(d, freq, ps))
        return out

    def dv_numeric(self, field: str):
        col = self._dv.get(field)
        if col is None:
            m = self.meta["dv"][field]
            n, dv = m["n"], self._maps["dv"]
            present = np.frombuffer(bytes(dv[m["present_off"]:m["present_off"] + n]), dtype=np.uint8).astype(bool)
            dt = "<f8" if m["type"] == "float" else "<i8"
            values = np.frombuffer(bytes(dv[m["values_off"]:m["values_off"] + 8 * n]), dtype=dt)
            col = self._dv[field] = (values, present)
        return col

    def dv_keyword(self, field: str):
        col = self._dv.get(field)
        if col is None:
            m = self.meta["dv"][field]
            dv = self._maps["dv"]
            pos = m["terms_off"]
            cnt, pos = get_varint(dv, pos)
            terms = []
            for _ in range(cnt):
                ln, pos = get_varint(dv, pos)
                terms.append(bytes(dv[pos:pos + ln]).decode())
                pos += ln
            ords = np.frombuffer(bytes(dv[m["ords_off"]:m["ords_off"] + 4 * m["n"]]), dtype="<i4")
            col = self._dv[field] = (terms, ords)
        return col

    def close(self) -> None:
        for f in self._fsts.values():
            f.release()
        self._tds.clear(); self._fsts.clear(); self._norms.clear(); self._dv.clear(); self.clear_cache()
        self.stored._cache.clear()
        for m in self._maps.values():
            if isinstance(m, mmap.mmap):
                m.close()
        self._maps = {k: b"" for k in self._maps}
