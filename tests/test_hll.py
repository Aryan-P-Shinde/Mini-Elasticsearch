import json, math, os, random, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from mini_es.hll import (HyperLogLogPlusPlus, hash_float64, hash_int64, hash_str,
                         precision_from_threshold)

M64 = (1 << 64) - 1


def ref_fmix(x: int) -> int:
    """Pure-Python reference for the vectorized mixer."""
    x = (x + 0x9E3779B97F4A7C15) & M64
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & M64
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & M64
    x ^= x >> 33
    return x


def sketch(hashes, threshold=3000):
    s = HyperLogLogPlusPlus(threshold)
    s.add_hashes(hashes)
    return s


def ints(lo, hi):
    return hash_int64(np.arange(lo, hi, dtype=np.int64))


def test_hash_matches_pure_python_reference():
    rng = random.Random(1)
    vals = [0, 1, -1, 2 ** 63 - 1, -2 ** 63, 12345] + [rng.randrange(-2 ** 63, 2 ** 63) for _ in range(300)]
    got = hash_int64(np.array(vals, dtype=np.int64)).tolist()
    assert got == [ref_fmix(v & M64) for v in vals]
    assert len(set(got)) == len(got)                                  # no collisions in a small sample
    f = hash_float64(np.array([0.0, -0.0, 1.5, -1.5]))
    assert f[0] == f[1] and len({int(x) for x in f}) == 3             # -0.0 == 0.0, others differ
    # avalanche sanity: consecutive ints should flip ~half the bits
    h = hash_int64(np.arange(2000)).astype(object)
    flips = [bin(int(h[i]) ^ int(h[i + 1])).count("1") for i in range(1999)]
    assert 28 < sum(flips) / len(flips) < 36


def test_string_hash_is_deterministic_across_processes():
    here = [hash_str(s) for s in ("alpha", "héllo", "")]
    code = ("import sys; sys.path.insert(0, %r); from mini_es.hll import hash_str; "
            "print([hash_str(s) for s in ('alpha', 'h\\u00e9llo', '')])" % os.path.join(os.path.dirname(__file__), ".."))
    env = {**os.environ, "PYTHONHASHSEED": "random"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout
    assert json.loads(out) == here                                    # builtin hash() would differ


def test_precision_mapping_matches_elasticsearch():
    assert precision_from_threshold(3000) == 14                       # ES default
    assert precision_from_threshold(100) == 10
    assert precision_from_threshold(40_000) == 18
    assert precision_from_threshold(1) == 4 and precision_from_threshold(10 ** 7) == 18
    assert HyperLogLogPlusPlus(3000).m == 16384
    try:
        precision_from_threshold(0); assert False
    except ValueError:
        pass


def test_sparse_mode_is_exact_then_goes_dense():
    s = HyperLogLogPlusPlus(3000)
    assert s.cardinality() == 0 and not s.dense
    s.add_hashes(ints(0, 3000))
    s.add_hashes(ints(0, 3000))                                       # duplicates change nothing
    assert not s.dense and s.cardinality() == 3000                    # exact up to the threshold
    s.add_hashes(ints(3000, 3001))
    assert s.dense
    assert abs(s.cardinality() - 3001) <= 3                           # continuous across the switch
    big = sketch(ints(0, 50_000))                                     # one big add skips the set entirely
    assert big.dense and big.hashes() is None
    z = HyperLogLogPlusPlus(3000); z._to_dense()
    assert z.cardinality() == 0


def test_dense_accuracy_over_the_whole_range():
    """The raw HLL estimator is biased around m/2..5m; the Ertl estimator must not be."""
    for thr in (100, 3000, 40_000):
        s0 = HyperLogLogPlusPlus(thr)
        sigma = 1.04 / math.sqrt(s0.m)
        for n in sorted({thr + 1, s0.m // 4, s0.m // 2, s0.m, 2 * s0.m, 5 * s0.m, 20 * s0.m}):
            if n <= thr or n > 600_000:
                continue
            est = sketch(ints(10_000_000, 10_000_000 + n), thr).cardinality()
            assert abs(est - n) / n < 4 * sigma, (thr, n, est)
    errs = []                                                          # average error over random sets
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n = 50_000
        errs.append(abs(sketch(hash_int64(rng.choice(2 ** 40, size=n, replace=False))).cardinality() - n) / n)
    assert sum(errs) / len(errs) < 0.015                              # expected ~0.65% for p=14


def sets(seed=0):
    rng = np.random.default_rng(seed)
    pool = hash_int64(rng.choice(2 ** 40, size=60_000, replace=False))
    return pool[:25_000], pool[15_000:45_000], pool[35_000:60_000], pool


def test_merge_is_exactly_the_sketch_of_the_union():
    a, b, c, pool = sets()
    A, B, C = sketch(a), sketch(b), sketch(c)
    union_ab = sketch(np.concatenate([a, b]))
    assert np.array_equal(A.copy().merge_from(B).registers(), union_ab.registers())
    assert np.array_equal(B.copy().merge_from(A).registers(), union_ab.registers())          # commutative
    left = A.copy().merge_from(B).merge_from(C)
    right = A.copy().merge_from(B.copy().merge_from(C))
    whole = sketch(pool)
    assert np.array_equal(left.registers(), right.registers())                               # associative
    assert np.array_equal(left.registers(), whole.registers()) and left.cardinality() == whole.cardinality()
    assert A.cardinality() == sketch(a).cardinality()                                        # inputs untouched by copy()


def test_merge_sparse_dense_combinations():
    a, b, _, pool = sets()
    small1, small2 = sketch(a[:1000]), sketch(b[:1000])
    both_small = small1.copy().merge_from(small2)
    assert not both_small.dense and both_small.cardinality() == len(set(a[:1000].tolist()) | set(b[:1000].tolist()))
    big = sketch(a)
    mixed = small2.copy().merge_from(big)                             # sparse <- dense
    ref = sketch(np.concatenate([b[:1000], a]))
    assert mixed.dense and np.array_equal(mixed.registers(), ref.registers())
    mixed2 = big.copy().merge_from(small2)                            # dense <- sparse
    assert np.array_equal(mixed2.registers(), ref.registers())
    many = HyperLogLogPlusPlus(3000)                                  # sparse + sparse that overflows -> dense
    many.merge_from(sketch(a[:2000])).merge_from(sketch(b[:2000]))
    assert many.dense
    try:
        HyperLogLogPlusPlus(3000).merge_from(HyperLogLogPlusPlus(100)); assert False
    except ValueError as e:
        assert "precision" in str(e)


def test_serialization_roundtrip():
    a, b, _, _ = sets()
    for s in (sketch(a[:500]), sketch(a), HyperLogLogPlusPlus()):
        wire = json.loads(json.dumps(s.to_dict()))                    # survives a JSON hop (shard transport)
        back = HyperLogLogPlusPlus.from_dict(wire)
        assert back.cardinality() == s.cardinality() and back.dense == s.dense
        if s.dense:
            assert np.array_equal(back.registers(), s.registers())
    merged = HyperLogLogPlusPlus.from_dict(sketch(a).to_dict()).merge_from(
        HyperLogLogPlusPlus.from_dict(sketch(b).to_dict()))
    assert merged.cardinality() == sketch(np.concatenate([a, b])).cardinality()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
