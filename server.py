"""Run:  MINI_ES_PATH=./data MINI_ES_VECTOR_DIM=384 uvicorn server:app --port 9200

Single node. Keep it at ONE worker: the index lives in this process's memory.
(For a sharded cluster see server_cluster.py / `python -m mini_es.launcher`.)

Env:
  MINI_ES_PATH            data dir (omit = in-memory only, nothing persisted)
  MINI_ES_FIELDS          text fields, default "title,body"
  MINI_ES_BOOSTS          e.g. "title=2,body=1"
  MINI_ES_VECTOR_DIM      enable vectors with this dimension
  MINI_ES_VECTOR_FIELD    doc key holding the embedding, default "vector"
  MINI_ES_METRIC          cosine | l2 (default cosine)
  MINI_ES_BUFFER_DOCS     docs per segment flush, default 1000
  MINI_ES_SYNONYMS_FILE   Solr-style synonym rules, applied at query time only
  MINI_ES_CACHE_REQUESTS  request-cache entries (0 = off), default 256
  MINI_ES_CACHE_POSTINGS  decoded postings cached per segment, default 200000
  MINI_ES_DOC_VALUES      typed filter/sort/agg fields, e.g. "price=float,year=int,brand=keyword,created=date"
  MINI_ES_MAX_BUCKETS     per-aggregation bucket limit, default 65536
"""
from mini_es.api import create_app
from mini_es.config import build_engine

app = create_app(build_engine())
