"""A shard = one MiniES engine behind a small JSON-in/JSON-out service.

Every method takes and returns plain JSON-able data, so the same service can be
called in-process (LocalTransport, used by tests to inject failures) or over HTTP
(HttpTransport, the real thing): the coordinator can't tell the difference.
"""
import inspect
import json
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .engine import MiniES
from .errors import HistoryTrimmed, StaleTerm


class ShardService:
    METHODS = ("ping", "info", "index", "bulk", "validate", "delete", "get", "fetch", "collect_stats",
               "query_phase", "match_all", "agg_phase", "terms", "analyze", "stats", "flush",
               "commit", "force_merge", "clear_caches",
               # replication
               "replica_state", "p_index", "p_bulk", "p_delete", "replicate", "ops_since", "term_at",
               "promote", "all_ids", "export", "load_docs", "finish_snapshot", "reset")

    def __init__(self, engine: MiniES, shard_id: int = 0, num_shards: int = 1):
        self.engine, self.shard_id, self.num_shards = engine, shard_id, num_shards
        if engine.path:        # a data dir belongs to ONE shard slot; mixing them up would misroute ids
            meta, path = {"shard_id": shard_id, "num_shards": num_shards}, os.path.join(engine.path, "shard.json")
            if os.path.exists(path):
                with open(path) as f:
                    have = json.load(f)
                if have != meta:
                    raise ValueError(f"data dir {engine.path} belongs to shard {have['shard_id']}/{have['num_shards']}, "
                                     f"but this process was started as shard {shard_id}/{num_shards}")
            else:
                with open(path + ".tmp", "w") as f:
                    json.dump(meta, f)
                os.replace(path + ".tmp", path)

    def call(self, method: str, params: dict) -> Any:
        if method not in self.METHODS:
            raise ValueError(f"unknown shard method '{method}'")
        fn = getattr(self, method)
        try:
            inspect.signature(fn).bind(**params)
        except TypeError as exc:
            raise ValueError(f"bad parameters for '{method}': {exc}") from None
        return fn(**params)

    # ---- topology / writes ----
    def ping(self):
        """Liveness only: takes no engine lock, so a node that is busy merging still answers it."""
        return {"pong": True, "shard_id": self.shard_id}

    def info(self):
        return {**self.engine.info(), "shard_id": self.shard_id, "num_shards": self.num_shards}

    def index(self, doc):
        return {"created": self.engine.index(doc)}

    def validate(self, docs):
        for d in docs:
            self.engine.validate_doc(d)
        return {"ok": True}

    def bulk(self, docs):
        created, updated = self.engine.index_many(docs)
        return {"created": created, "updated": updated}

    def delete(self, id):
        return {"deleted": self.engine.delete(id)}

    # ---- replication: primary side (term-fenced), replica side, recovery ----
    def _adopt_term(self, term: int) -> None:
        if term < self.engine.primary_term:
            raise StaleTerm(f"term {term} < {self.engine.primary_term}: this copy has seen a newer primary")
        if term > self.engine.primary_term:
            self.engine.set_primary_term(term)

    def replica_state(self):
        return {**self.engine.seq_state(), "live_docs": self.engine.info()["live_docs"]}

    def p_index(self, doc, term):
        self._adopt_term(term)
        created, seq = self.engine.index_seq(doc)
        return {"created": created, "seq": seq, "term": self.engine.primary_term}

    def p_bulk(self, docs, term):
        self._adopt_term(term)
        created, updated, last_seq = self.engine.index_many_seq(docs)
        return {"created": created, "updated": updated, "last_seq": last_seq, "term": self.engine.primary_term}

    def p_delete(self, id, term):
        self._adopt_term(term)
        deleted, seq = self.engine.delete_seq(id)
        return {"deleted": deleted, "seq": seq, "term": self.engine.primary_term}

    def replicate(self, ops):
        return self.engine.apply_ops(ops)

    def ops_since(self, seq, limit=5000):
        try:
            return {"ops": self.engine.ops_since(seq, limit)}
        except HistoryTrimmed:
            return {"trimmed": True, "ops": []}

    def term_at(self, seq):
        return {"term": self.engine.term_at(seq)}

    def promote(self, term):
        self.engine.set_primary_term(term)
        return self.replica_state()

    def all_ids(self):
        return {"ids": self.engine.all_ids()}

    def export(self, ids):
        return {"docs": self.engine.export_docs(ids)}

    def load_docs(self, docs):
        self.engine.load_docs(docs)
        return {"ok": True}

    def finish_snapshot(self, seq, last_term, term):
        self.engine.finish_snapshot(seq, last_term, term)
        return {"ok": True}

    def reset(self):
        self.engine.reset()
        return {"ok": True}

    # ---- reads ----
    def get(self, id):
        return {"source": self.engine.get(id)}

    def fetch(self, ids):
        return {"sources": [[i, self.engine.get(i)] for i in ids]}

    def collect_stats(self, query=None, operator="or"):
        return self.engine.collect_stats(query, operator)

    def query_phase(self, **kw):
        return self.engine.query_phase(**kw)

    def match_all(self, k=10):
        return {"hits": self.engine.match_all(k)}

    def agg_phase(self, aggs, query=None, filters=None, operator="or"):
        return self.engine.agg_phase(aggs, query, filters, operator)

    def terms(self, field, prefix="", limit=20):
        return {"terms": [[t, df] for t, df in self.engine.terms(field, prefix, limit)]}

    def analyze(self, text, which="index"):
        return {"tokens": self.engine.analyze(text, which)}

    # ---- admin ----
    def stats(self):
        return self.engine.stats()

    def flush(self):
        self.engine.flush()
        return {"ok": True}

    def commit(self):
        if not self.engine.path:
            raise ValueError("this shard has no data path (in-memory): nothing to commit")
        self.engine.commit()
        return {"ok": True}

    def force_merge(self):
        self.engine.force_merge()
        return {"ok": True}

    def clear_caches(self):
        self.engine.clear_caches()
        return {"ok": True}


def create_shard_app(service: ShardService) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if service.engine.path:
            service.engine.close()            # graceful stop = final commit

    app = FastAPI(title=f"mini-es shard {service.shard_id}/{service.num_shards}", lifespan=lifespan)

    @app.exception_handler(ValueError)
    async def _bad_request(_, exc: ValueError):
        return JSONResponse({"error": str(exc)}, status_code=400)

    @app.exception_handler(StaleTerm)
    async def _stale(_, exc: StaleTerm):
        return JSONResponse({"error": str(exc)}, status_code=409)

    @app.get("/shard/_health")
    def health():
        return {"ok": True, "shard_id": service.shard_id, "num_shards": service.num_shards}

    @app.post("/shard/{method}")
    def call(method: str, params: dict[str, Any] = Body(...)):
        if method not in ShardService.METHODS:
            raise HTTPException(404, f"unknown shard method '{method}'")
        return service.call(method, params)

    return app
