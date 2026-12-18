import math


def idf(num_docs: int, doc_freq: int) -> float:
    # Lucene's non-negative variant
    return math.log(1 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))


def bm25(tf: float, dl: int, avgdl: float, idf_val: float,
         k1: float = 1.2, b: float = 0.75) -> float:
    if avgdl == 0:
        return 0.0
    norm = tf + k1 * (1 - b + b * dl / avgdl)
    return idf_val * tf * (k1 + 1) / norm
