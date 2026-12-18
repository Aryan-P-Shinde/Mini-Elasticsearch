import time, numpy as np
from mini_es.hnsw import HNSW

N, DIM, NQ, K = 10_000, 64, 100, 10
rng = np.random.default_rng(0)
X = rng.standard_normal((N, DIM)).astype(np.float32)
h = HNSW(DIM, M=16, ef_construction=100)
t = time.time()
for i in range(N):
    h.add(i, X[i])
print(f"build {N} x {DIM}: {time.time()-t:.1f}s")
Q = rng.standard_normal((NQ, DIM)).astype(np.float32)
t = time.time(); truth = [{i for i, _ in h.exact_search(q, K)} for q in Q]
bf = (time.time() - t) / NQ * 1000
print(f"brute force: {bf:.2f} ms/query")
for ef in (10, 32, 64, 128, 256):
    t = time.time()
    got = [{i for i, _ in h.search(q, K, ef=ef)} for q in Q]
    ms = (time.time() - t) / NQ * 1000
    r = sum(len(a & b) for a, b in zip(truth, got)) / (NQ * K)
    print(f"ef={ef:<4} recall@{K}={r:.3f}  {ms:.2f} ms/query")
