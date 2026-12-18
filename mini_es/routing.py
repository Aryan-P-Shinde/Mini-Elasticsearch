"""Document -> shard routing: shard = hash(id) % num_shards (like ES's _routing).
Deterministic across processes and restarts (blake2b, not Python's randomized hash()).
The shard count is fixed for the life of an index: changing it would re-route
existing ids, so it needs a reindex (ES has the same constraint)."""
from .hll import hash_str


def shard_for(doc_id, num_shards: int) -> int:
    return hash_str(str(doc_id)) % num_shards
