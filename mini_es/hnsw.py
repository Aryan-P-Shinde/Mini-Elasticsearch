"""HNSW (Malkov & Yashunin) from scratch.

Multi-layer proximity graph. Each node gets a random max layer
(exponentially decaying); upper layers are sparse "express lanes", layer 0 has
everything. Search = greedy descent through upper layers, then a best-first
beam search (width `ef`) on layer 0.

Metrics: "cosine" (vectors are normalized on insert, score = cosine sim) or
"l2" (score = -distance). Higher score is always better, same as BM25.
Deletes are tombstones: deleted nodes still route traffic but are never
returned. Rebuild (or merge segments) to reclaim them.
"""
import heapq
import json
import math
import random

import numpy as np


class HNSW:
    def __init__(self, dim: int, M: int = 16, ef_construction: int = 200,
                 metric: str = "cosine", seed: int = 0):
        assert metric in ("cosine", "l2")
        self.dim, self.M, self.M0 = dim, M, 2 * M
        self.ef_construction = ef_construction
        self.metric = metric
        self.ml = 1.0 / math.log(M)
        self._rng = random.Random(seed)

        self._vecs = np.zeros((1024, dim), dtype=np.float32)
        self.n = 0
        self.ids: list = []                    # node -> external id
        self.levels: list[int] = []
        self.graph: list[list[list[int]]] = []  # graph[node][layer] -> neighbors
        self.entry = -1
        self.max_level = -1
        self.deleted: set[int] = set()
        self.id2node: dict = {}

    # ---------------- distance ----------------
    def _dist_many(self, q: np.ndarray, nodes) -> np.ndarray:
        v = self._vecs[nodes]
        if self.metric == "cosine":
            return 1.0 - v @ q
        d = v - q
        return np.einsum("ij,ij->i", d, d)

    def _prep(self, vec) -> np.ndarray:
        q = np.asarray(vec, dtype=np.float32)
        if q.shape != (self.dim,):
            raise ValueError(f"expected dim {self.dim}, got {q.shape}")
        if self.metric == "cosine":
            norm = np.linalg.norm(q)
            if norm == 0:
                raise ValueError("zero vector")
            q = q / norm
        return q

    def _score(self, dist: float) -> float:
        return 1.0 - dist if self.metric == "cosine" else -dist

    # ---------------- core graph search ----------------
    def _search_layer(self, q, eps: list[tuple[float, int]], ef: int, layer: int, accept=None):
        """Best-first beam search on one layer. Returns [(dist, node)] ascending.
        `accept(node)` restricts what may enter the RESULT set; non-accepted
        nodes are still traversed (they route to accepted ones), which is how
        filtered HNSW works without breaking graph connectivity."""
        visited = {n for _, n in eps}
        cand = list(eps)
        heapq.heapify(cand)                              # min-heap: closest first
        res = [(-d, n) for d, n in eps if accept is None or accept(n)]
        heapq.heapify(res)                               # max-heap: furthest on top
        while len(res) > ef:
            heapq.heappop(res)
        while cand:
            d, c = heapq.heappop(cand)
            if len(res) >= ef and d > -res[0][0]:
                break
            nbrs = [x for x in self.graph[c][layer] if x not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            ds = self._dist_many(q, nbrs)
            for x, dx in zip(nbrs, ds.tolist()):
                if len(res) < ef or dx < -res[0][0]:
                    heapq.heappush(cand, (dx, x))
                    if accept is None or accept(x):
                        heapq.heappush(res, (-dx, x))
                        if len(res) > ef:
                            heapq.heappop(res)
        return sorted((-nd, n) for nd, n in res)

    def _select(self, cands: list[tuple[float, int]], m: int) -> list[int]:
        """Neighbor-selection heuristic (paper's Alg. 4): keep a candidate only if
        it's closer to the base point than to every neighbor already kept. This
        spreads edges across directions/clusters instead of piling them up in
        one dense blob. Pruned ones backfill if we're under m."""
        chosen: list[int] = []
        pruned: list[int] = []
        for d, c in cands:                       # cands sorted ascending
            if len(chosen) >= m:
                break
            if chosen:
                to_chosen = self._dist_many(self._vecs[c], chosen)
                if (to_chosen < d).any():
                    pruned.append(c)
                    continue
            chosen.append(c)
        for c in pruned:
            if len(chosen) >= m:
                break
            chosen.append(c)
        return chosen

    # ---------------- insert ----------------
    def add(self, ext_id, vec) -> None:
        if ext_id in self.id2node:
            self.delete(ext_id)                  # update = tombstone + new node
        q = self._prep(vec)
        node = self.n
        if node >= len(self._vecs):
            self._vecs = np.vstack([self._vecs, np.zeros_like(self._vecs)])
        self._vecs[node] = q
        self.n += 1
        self.ids.append(ext_id)
        self.id2node[ext_id] = node
        level = int(-math.log(1.0 - self._rng.random()) * self.ml)
        self.levels.append(level)
        self.graph.append([[] for _ in range(level + 1)])

        if self.entry == -1:
            self.entry, self.max_level = node, level
            return

        d0 = float(self._dist_many(q, [self.entry])[0])
        eps = [(d0, self.entry)]
        for layer in range(self.max_level, level, -1):       # greedy descent
            eps = self._search_layer(q, eps, 1, layer)[:1]
        for layer in range(min(level, self.max_level), -1, -1):
            W = self._search_layer(q, eps, self.ef_construction, layer)
            mmax = self.M0 if layer == 0 else self.M
            nbrs = self._select(W, self.M)
            self.graph[node][layer] = nbrs
            for nb in nbrs:                                   # bidirectional + prune
                lst = self.graph[nb][layer]
                lst.append(node)
                if len(lst) > mmax:
                    ds = self._dist_many(self._vecs[nb], lst)
                    ranked = sorted(zip(ds.tolist(), lst))
                    self.graph[nb][layer] = self._select(ranked, mmax)
            eps = W
        if level > self.max_level:
            self.entry, self.max_level = node, level

    def vector_at(self, node: int) -> np.ndarray:
        """Stored (normalized, for cosine) vector of an internal node."""
        return self._vecs[node]

    def delete(self, ext_id) -> bool:
        node = self.id2node.pop(ext_id, None)
        if node is None:
            return False
        self.deleted.add(node)
        return True

    # ---------------- query ----------------
    def _accepter(self, accept):
        deleted, ids = self.deleted, self.ids
        if accept is None:
            return (lambda n: n not in deleted) if deleted else None
        return lambda n: n not in deleted and accept(ids[n])

    def search(self, vec, k: int = 10, ef: int | None = None,
               accept=None) -> list[tuple[object, float]]:
        """Approximate top-k. Returns [(ext_id, score)] best first.
        `accept(ext_id) -> bool` filters results (tombstones are always excluded)."""
        if self.entry == -1 or len(self.id2node) == 0:
            return []
        q = self._prep(vec)
        ef = max(ef or 50, k)
        eps = [(float(self._dist_many(q, [self.entry])[0]), self.entry)]
        for layer in range(self.max_level, 0, -1):
            eps = self._search_layer(q, eps, 1, layer)[:1]
        W = self._search_layer(q, eps, ef, 0, accept=self._accepter(accept))
        return [(self.ids[n], self._score(d)) for d, n in W][:k]

    def exact_search(self, vec, k: int = 10, only=None) -> list[tuple[object, float]]:
        """Brute force over live nodes (or just the ext ids in `only`).
        Ground truth for recall tests, and the fallback for very selective filters."""
        q = self._prep(vec)
        if only is None:
            live = np.array([i for i in range(self.n) if i not in self.deleted])
        else:
            live = np.array([self.id2node[i] for i in only if i in self.id2node])
        if len(live) == 0:
            return []
        ds = self._dist_many(q, live)
        order = np.argsort(ds)[:k]
        return [(self.ids[live[i]], self._score(float(ds[i]))) for i in order]

    # ---------------- persistence ----------------
    def save(self, path: str) -> None:
        meta = {
            "dim": self.dim, "M": self.M, "ef_construction": self.ef_construction,
            "metric": self.metric, "ids": self.ids, "levels": self.levels,
            "graph": self.graph, "entry": self.entry, "max_level": self.max_level,
            "deleted": sorted(self.deleted),
        }
        np.savez_compressed(path, vecs=self._vecs[: self.n], meta=np.array(json.dumps(meta)))

    @classmethod
    def load(cls, path: str) -> "HNSW":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        h = cls(meta["dim"], meta["M"], meta["ef_construction"], meta["metric"])
        vecs = z["vecs"]
        h.n = len(vecs)
        h._vecs = np.vstack([vecs, np.zeros((max(1024 - h.n, 0), h.dim), dtype=np.float32)])
        h.ids, h.levels, h.graph = meta["ids"], meta["levels"], meta["graph"]
        h.entry, h.max_level = meta["entry"], meta["max_level"]
        h.deleted = set(meta["deleted"])
        h.id2node = {e: i for i, e in enumerate(h.ids) if i not in h.deleted}
        return h
