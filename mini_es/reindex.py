"""Change the shard count (or any index-time setting): the shard count is fixed for an index
because it determines where every id lives, so the way to change it is to copy the docs into a new
cluster. Works between any two engines/clusters; embeddings and doc values travel with the docs.

    new = Cluster([...6 shards...])
    reindex(old_cluster, new)
"""


def reindex(src, dst, batch: int = 500) -> int:
    """Copy every live doc from `src` (Cluster) into `dst` (Cluster or MiniES). Returns the count."""
    n = 0
    for docs in src.scan_docs(batch):
        dst.index_many(docs)
        n += len(docs)
    return n
