import heapq


def top_k(scores: dict[int, float], k: int) -> list[tuple[int, float]]:
    """Top-K via a size-K min-heap: O(n log k), never sorts everything.
    Ties break toward the lower doc_id."""
    heap: list[tuple[float, int]] = []  # (score, -doc_id) -> min-heap
    for doc_id, score in scores.items():
        item = (score, -doc_id)
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    return [(-nid, s) for s, nid in sorted(heap, reverse=True)]
