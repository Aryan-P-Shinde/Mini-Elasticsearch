"""HyperLogLog++-style cardinality sketch: approximate distinct counts that are
tiny, and MERGEABLE (the property that lets per-segment / per-shard partials
combine into an exact-as-possible global answer).

From HLL++ (Heule, Nunkesser, Hall - Google, 2013):
  * a 64-bit hash, so no large-range correction is needed;
  * a sparse mode: below `precision_threshold` distinct values we just keep the
    set of hashes, so small counts are essentially exact (this is also how
    Elasticsearch behaves);
  * dense mode above it: m = 2^p registers holding the max "rank" (position of
    the first 1-bit) seen per bucket; sketches merge by element-wise max, and
    merging is exact: max-merge of registers == registers of the union.
  * precision is derived from precision_threshold exactly like ES does
    (threshold 3000 -> p = 14 -> 16384 registers, ~0.8% standard error).

ONE DELIBERATE DEVIATION: HLL++ corrects the raw estimator's small/mid-range bias
with ~15 x 200 empirically measured lookup constants. I don't reproduce those
from memory; instead the dense estimator is Otmar Ertl's improved estimator
(2017, "New cardinality estimation algorithms for HyperLogLog sketches"; the
one Redis uses), which is accurate over the whole range with no tables. Accuracy
is verified empirically in tests/test_hll.py and bench_analytics.py.
"""
import base64
import hashlib
import math

import numpy as np

MIN_P, MAX_P = 4, 18
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xFF51AFD7ED558CCD)
_C2 = np.uint64(0xC4CEB9FE1A85EC53)
_S33 = np.uint64(33)
_ALPHA_INF = 1.0 / (2.0 * math.log(2.0))


def _fmix64(x: np.ndarray) -> np.ndarray:
    """murmur3's 64-bit finalizer (a bijection with full avalanche) on uint64 arrays."""
    with np.errstate(over="ignore"):
        x = x + _GOLDEN              # so that 0 doesn't hash to 0
        x ^= x >> _S33
        x = x * _C1
        x ^= x >> _S33
        x = x * _C2
        x ^= x >> _S33
    return x


def hash_int64(a) -> np.ndarray:
    return _fmix64(np.ascontiguousarray(a, dtype=np.int64).view(np.uint64))


def hash_float64(a) -> np.ndarray:
    # + 0.0 turns -0.0 into 0.0 so equal values hash equally
    return _fmix64(np.ascontiguousarray(np.asarray(a, dtype=np.float64) + 0.0).view(np.uint64))


def hash_str(s: str) -> int:
    """Deterministic across processes (Python's built-in str hash is randomized)."""
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def precision_from_threshold(threshold: int) -> int:
    """Elasticsearch's mapping from precision_threshold to HLL precision."""
    if threshold < 1:
        raise ValueError("precision_threshold must be >= 1")
    entries = math.ceil(threshold / 0.75)
    return min(max((entries * 4).bit_length(), MIN_P), MAX_P)


def _sigma(x: float) -> float:
    if x == 1.0:
        return math.inf
    y, z = 1.0, x
    while True:
        x *= x
        z_old = z
        z += x * y
        y += y
        if z == z_old:
            return z


def _tau(x: float) -> float:
    if x == 0.0 or x == 1.0:
        return 0.0
    y, z = 1.0, 1.0 - x
    while True:
        x = math.sqrt(x)
        z_old = z
        y *= 0.5
        z -= (1.0 - x) ** 2 * y
        if z == z_old:
            return z / 3.0


class HyperLogLogPlusPlus:
    def __init__(self, precision_threshold: int = 3000):
        self.threshold = min(int(precision_threshold), 40_000)
        self.p = precision_from_threshold(self.threshold)
        self.m = 1 << self.p
        self._set: set[int] | None = set()          # sparse mode: exact set of 64-bit hashes
        self._regs: np.ndarray | None = None        # dense mode: m uint8 registers

    @property
    def dense(self) -> bool:
        return self._regs is not None

    # ------------------------------------------------------------------ adding
    def add_hashes(self, hashes) -> None:
        """Add an array of 64-bit hashes."""
        h = np.asarray(hashes, dtype=np.uint64)
        if len(h) == 0:
            return
        if self._regs is None:
            u = np.unique(h)
            if len(u) <= self.threshold:                   # else the union alone already overflows
                fresh = set(u.tolist()) - self._set        # only genuinely new hashes count
                if len(self._set) + len(fresh) <= self.threshold:
                    self._set |= fresh
                    return
            self._to_dense()
        self._add_dense(h)

    def _to_dense(self) -> None:
        self._regs = np.zeros(self.m, dtype=np.uint8)
        old, self._set = self._set, None
        if old:
            self._add_dense(np.fromiter(old, dtype=np.uint64, count=len(old)))

    def _add_dense(self, h: np.ndarray) -> None:
        p = self.p
        idx = (h >> np.uint64(64 - p)).astype(np.intp)       # top p bits pick the register
        w = h << np.uint64(p)                                # remaining q = 64-p bits, left-aligned
        hi = (w >> np.uint64(32)).astype(np.float64)         # exact: < 2^32
        lo = (w & np.uint64(0xFFFFFFFF)).astype(np.float64)
        bit_length = np.where(hi > 0, 32 + np.frexp(hi)[1], np.frexp(lo)[1])   # exact bit length of w
        rank = np.where(w == 0, 64 - p + 1, 64 - bit_length + 1)             # 1-based first 1-bit, q+1 if none
        np.maximum.at(self._regs, idx, rank.astype(np.uint8))

    # ----------------------------------------------------------------- merging
    def merge_from(self, other: "HyperLogLogPlusPlus") -> "HyperLogLogPlusPlus":
        if other.p != self.p:
            raise ValueError(f"cannot merge sketches of different precision ({self.p} vs {other.p})")
        if other._regs is None:                              # other is sparse
            if other._set:
                self.add_hashes(np.fromiter(other._set, dtype=np.uint64, count=len(other._set)))
            return self
        if self._regs is None:
            self._to_dense()
        np.maximum(self._regs, other._regs, out=self._regs)  # exact: max-merge == sketch of the union
        return self

    def copy(self) -> "HyperLogLogPlusPlus":
        c = HyperLogLogPlusPlus(self.threshold)
        c._set = set(self._set) if self._set is not None else None
        c._regs = self._regs.copy() if self._regs is not None else None
        return c

    # ---------------------------------------------------------------- estimate
    def cardinality(self) -> int:
        if self._regs is None:
            return len(self._set)                            # sparse: exact
        m, q = self.m, 64 - self.p
        hist = np.bincount(self._regs, minlength=q + 2).tolist()   # hist[k] = #registers == k
        z = m * _tau(1.0 - hist[q + 1] / m)
        for k in range(q, 0, -1):
            z = 0.5 * (z + hist[k])
        z += m * _sigma(hist[0] / m)
        if math.isinf(z):                                    # all registers zero
            return 0
        return int(round(_ALPHA_INF * m * m / z))

    # --------------------------------------------------------------- transport
    def to_dict(self) -> dict:
        d = {"p": self.p, "threshold": self.threshold}
        if self._regs is None:
            d["sparse"] = sorted(self._set)
        else:
            d["dense"] = base64.b64encode(self._regs.tobytes()).decode()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HyperLogLogPlusPlus":
        s = cls(d["threshold"])
        if s.p != d["p"]:
            raise ValueError("corrupt sketch: precision does not match threshold")
        if "sparse" in d:
            s._set = set(d["sparse"])
        else:
            s._set, s._regs = None, np.frombuffer(base64.b64decode(d["dense"]), dtype=np.uint8).copy()
        return s

    def registers(self):
        return self._regs

    def hashes(self):
        return self._set
