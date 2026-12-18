"""Build an engine from MINI_ES_* environment variables (shared by the single-node
server and by shard processes, so every shard of a cluster is configured identically)."""
import os

from .analyzer import english_analyzer
from .engine import MiniES


def build_engine(env=None) -> MiniES:
    env = os.environ if env is None else env
    get = env.get
    boosts = {}
    for part in filter(None, get("MINI_ES_BOOSTS", "").split(",")):
        name, _, val = part.partition("=")
        boosts[name.strip()] = float(val)
    dim = get("MINI_ES_VECTOR_DIM")
    search_analyzer = None
    if get("MINI_ES_SYNONYMS_FILE"):
        with open(get("MINI_ES_SYNONYMS_FILE")) as f:
            search_analyzer = english_analyzer(synonyms=f.read().splitlines())
    doc_values = {}
    for part in filter(None, get("MINI_ES_DOC_VALUES", "").split(",")):
        name, _, typ = part.partition("=")
        doc_values[name.strip()] = typ.strip()
    return MiniES(
        fields=tuple(f.strip() for f in get("MINI_ES_FIELDS", "title,body").split(",")),
        boosts=boosts,
        path=get("MINI_ES_PATH"),
        max_buffered_docs=int(get("MINI_ES_BUFFER_DOCS", "1000")),
        vector_dim=int(dim) if dim else None,
        vector_field=get("MINI_ES_VECTOR_FIELD", "vector"),
        vector_metric=get("MINI_ES_METRIC", "cosine"),
        search_analyzer=search_analyzer,
        doc_values=doc_values,
        max_buckets=int(get("MINI_ES_MAX_BUCKETS", "65536")),
        cache_requests=int(get("MINI_ES_CACHE_REQUESTS", "256")),
        cache_postings=int(get("MINI_ES_CACHE_POSTINGS", "200000")),
        history_ops=int(get("MINI_ES_HISTORY_OPS", "0")),
        fst_fields=True if get("MINI_ES_FST", "").strip().lower() in ("1", "all", "true")
        else tuple(f.strip() for f in get("MINI_ES_FST", "").split(",") if f.strip()),
        fst_suffix_fields=True if get("MINI_ES_FST_SUFFIX", "").strip().lower() in ("1", "all", "true")
        else tuple(f.strip() for f in get("MINI_ES_FST_SUFFIX", "").split(",") if f.strip()),
    )
