"""Mergeable t-digest for percentiles (Dunning & Ertl), vectorised with numpy.

A digest is a sorted list of centroids (mean, weight). Quantile accuracy is best at the tails, which is
where percentile queries (p95, p99) live: the k-scale below lets centroids near q=0 / q=1 stay tiny.

Two properties matter for this engine:

* **Exact while small.** Values are kept as weight-1 centroids until there are more than `exact_limit`
  of them (20 x compression, i.e. 2000 at the default 100). Below that, percentiles are exact and merging
  is order-independent, so tiny indexes and unit tests see no approximation at all.
* **Mergeable.** `merge_from` concatenates centroids and re-compresses, so per-segment digests combine
  into per-shard digests and then into the coordinator's, like the HLL sketches do. Above the exact
  limit the merged result depends (slightly) on merge order: that is inherent to t-digest, and tests
  check the rank error instead of equality.

Compression: bucket centroids by floor(k(q)) with k(q) = compression/pi * asin(2q - 1), which gives about
`compression` centroids in total and puts roughly q(1-q)-proportional mass in each (small at the tails).
Quantiles interpolate linearly between centroid centres, with the true min and max as end points.
"""
import math

import numpy as np


class TDigest:
    def __init__(self, compression: float = 100.0, exact_limit: int | None = None):
        if not compression > 0:
            raise ValueError("compression must be positive")
        self.compression = float(compression)
        self.exact_limit = int(exact_limit) if exact_limit else max(int(20 * compression), 32)
        self.means = np.empty(0, dtype=np.float64)       # sorted ascending
        self.weights = np.empty(0, dtype=np.float64)
        self.min = math.inf
        self.max = -math.inf

    # ------------------------------------------------------------ building
    @property
    def count(self) -> int:
        return int(round(float(self.weights.sum()))) if len(self.weights) else 0

    def __len__(self) -> int:
        return len(self.means)

    def _install(self, means: np.ndarray, weights: np.ndarray) -> None:
        order = np.argsort(means, kind="stable")
        self.means, self.weights = means[order], weights[order]
        if len(self.means) > self.exact_limit:
            self._compress()

    def add_values(self, values) -> None:
        v = np.asarray(values, dtype=np.float64).ravel()
        v = v[~np.isnan(v)]
        if len(v) == 0:
            return
        self.min = min(self.min, float(v.min()))
        self.max = max(self.max, float(v.max()))
        self._install(np.concatenate([self.means, v]), np.concatenate([self.weights, np.ones(len(v))]))

    def merge_from(self, other: "TDigest") -> None:
        if len(other.means) == 0:
            return
        self.min = min(self.min, other.min)
        self.max = max(self.max, other.max)
        self._install(np.concatenate([self.means, other.means]), np.concatenate([self.weights, other.weights]))

    def _compress(self) -> None:
        m, w = self.means, self.weights
        total = w.sum()
        q_mid = (np.cumsum(w) - w / 2.0) / total
        k = self.compression / math.pi * np.arcsin(np.clip(2.0 * q_mid - 1.0, -1.0, 1.0))
        ids = np.floor(k).astype(np.int64)
        starts = np.flatnonzero(np.concatenate([[True], ids[1:] != ids[:-1]]))
        nw = np.add.reduceat(w, starts)
        self.means = np.add.reduceat(m * w, starts) / nw
        self.weights = nw

    # ------------------------------------------------------------ queries
    def _axes(self):
        """x = rank positions (0, centre of each centroid, n), y = values (min, means, max)."""
        n = float(self.weights.sum())
        centres = np.cumsum(self.weights) - self.weights / 2.0
        xs = np.concatenate([[0.0], centres, [n]])
        ys = np.concatenate([[self.min], self.means, [self.max]])
        return xs, ys, n

    def quantile(self, q: float) -> float | None:
        """Value at quantile q in [0, 1]; None for an empty digest."""
        if len(self.means) == 0:
            return None
        if not 0.0 <= q <= 1.0:
            raise ValueError("quantile must be within [0, 1]")
        xs, ys, n = self._axes()
        return float(np.interp(q * n, xs, ys))

    def rank(self, x: float) -> float | None:
        """Fraction of values <= x (0..1); None for an empty digest."""
        if len(self.means) == 0:
            return None
        if x < self.min:
            return 0.0
        if x >= self.max:
            return 1.0
        xs, ys, n = self._axes()
        return float(np.interp(x, ys, xs) / n)

    # ------------------------------------------------------------ wire form (plain JSON-able data)
    def to_dict(self) -> dict:
        return {"c": self.compression, "x": self.exact_limit, "m": self.means.tolist(),
                "w": self.weights.tolist(),
                "min": None if not len(self.means) else self.min,
                "max": None if not len(self.means) else self.max}

    @classmethod
    def from_dict(cls, d: dict) -> "TDigest":
        t = cls(d["c"], d["x"])
        t.means = np.asarray(d["m"], dtype=np.float64)
        t.weights = np.asarray(d["w"], dtype=np.float64)
        if len(t.means):
            t.min, t.max = float(d["min"]), float(d["max"])
        return t
