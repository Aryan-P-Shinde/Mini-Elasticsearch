"""HTTP API around MiniES. Endpoints loosely mirror Elasticsearch's shape.

PUT    /docs/{id}      index/replace one doc (body = fields [+ vector])
GET    /docs/{id}      fetch source
DELETE /docs/{id}      delete
POST   /_bulk          {"docs": [{"id": ..., ...}, ...]}
POST   /_search        text, vector, hybrid or filter-only; optional `aggs` (k=0: aggs only)
POST   /_analyze       show the tokens an analyzer produces for some text
GET    /_terms         browse the term dictionary (?field=&prefix=&limit=)
POST   /_cache/clear   drop request/filter-mask/postings caches (counters kept)
GET    /_stats         segments / vectors / buffer (cluster: + replication state per shard)
POST   /_cluster/heal  cluster only: failover + resync of copies
POST   /_flush         seal buffer into a segment (+ run merge policy)
POST   /_commit        persist segments + manifest, truncate translog
POST   /_forcemerge    merge everything into one segment
"""
import time
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .engine import MiniES
from .errors import ShardError


class SearchRequest(BaseModel):
    query: Optional[str] = None
    vector: Optional[list[float]] = None
    k: int = Field(10, ge=0, le=1000)                   # 0 = aggregations only
    operator: Literal["or", "and"] = "or"
    ef: int = Field(64, ge=1, le=10_000)                 # HNSW beam width
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = Field(60, ge=1)
    window: Optional[int] = Field(None, ge=1, le=10_000)
    weights: tuple[float, float] = (1.0, 1.0)            # (text, vector)
    filters: Optional[dict[str, Any]] = None             # doc-values fields, AND-combined
    sort: Optional[list[str]] = None                     # e.g. ["price:asc", "_score"]
    aggs: Optional[dict[str, Any]] = None                # aggregations over ALL matches
    search_type: Optional[Literal["query_then_fetch", "dfs_query_then_fetch"]] = None   # clusters only


class AnalyzeRequest(BaseModel):
    text: str
    analyzer: Literal["index", "search"] = "index"


class BulkRequest(BaseModel):
    docs: list[dict[str, Any]]


def create_app(engine) -> FastAPI:        # a MiniES, or a Cluster (same interface)
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if engine.path:
            engine.close()          # graceful shutdown = final commit

    app = FastAPI(title="Mini Elasticsearch", lifespan=lifespan)
    app.state.engine = engine
    if callable(getattr(engine, "mount", None)):        # an HA coordinator adds its leader gate + raft endpoints
        engine.mount(app)

    @app.exception_handler(ValueError)
    async def _bad_request(_, exc: ValueError):
        return JSONResponse({"error": str(exc)}, status_code=400)

    @app.exception_handler(ShardError)
    async def _shard_failed(_, exc: ShardError):        # a shard couldn't answer: loud, never partial
        return JSONResponse({"error": str(exc)}, status_code=503)

    ui_dir = Path(__file__).parent / "ui"

    @app.get("/ui", include_in_schema=False)
    def ui():
        return FileResponse(ui_dir / "index.html", headers={"cache-control": "no-cache"})

    @app.get("/ui/legal", include_in_schema=False)
    def ui_legal():
        return FileResponse(ui_dir / "legal.html", headers={"cache-control": "no-cache"})

    @app.get("/")
    def root():
        return {"name": "mini-es", "docs": engine.stats()["live_docs"]}

    @app.put("/docs/{doc_id}")
    def put_doc(doc_id: str, body: dict[str, Any]):
        doc = {**body, "id": doc_id}
        created = engine.index(doc)
        return {"id": doc_id, "result": "created" if created else "updated"}

    @app.get("/docs/{doc_id}")
    def get_doc(doc_id: str):
        src = engine.get(doc_id)
        if src is None:
            raise HTTPException(404, f"doc '{doc_id}' not found")
        return {"id": doc_id, "found": True, "source": src}

    @app.delete("/docs/{doc_id}")
    def delete_doc(doc_id: str):
        if not engine.delete(doc_id):
            raise HTTPException(404, f"doc '{doc_id}' not found")
        return {"id": doc_id, "result": "deleted"}

    @app.post("/_bulk")
    def bulk(req: BulkRequest):
        for d in req.docs:                       # validate all first: no half-applied bulks
            if "id" not in d:
                raise ValueError("every bulk doc needs an 'id'")
        created, updated = engine.index_many([{**d, "id": str(d["id"])} for d in req.docs])
        return {"created": created, "updated": updated}

    @app.post("/_search")
    def search(req: SearchRequest):
        t = time.perf_counter()
        kw = dict(operator=req.operator, vector=req.vector, filters=req.filters, sort=req.sort,
                  ef=req.ef, fusion=req.fusion, rrf_k=req.rrf_k, window=req.window, weights=req.weights)
        if req.search_type and getattr(engine, "is_cluster", False):
            kw["search_type"] = req.search_type
        if req.aggs:
            hits, aggregations = engine.search_with_aggs(req.aggs, req.query, k=req.k, **kw)
        else:
            hits, aggregations = engine.search(req.query, k=req.k, **kw), None
        out = {
            "took_ms": round((time.perf_counter() - t) * 1000, 2),
            "total": len(hits),
            "hits": [{"id": h.id, "score": h.score, "source": h.source, "parts": h.parts}
                     for h in hits],
        }
        if aggregations is not None:
            out["aggregations"] = aggregations
        return out

    @app.post("/_analyze")
    def analyze(req: AnalyzeRequest):
        return {"tokens": engine.analyze(req.text, req.analyzer)}

    @app.get("/_terms")
    def terms(field: str, prefix: str = "", limit: int = Query(20, ge=1, le=1000)):
        """Browse the sorted term dictionary (what prefix/fuzzy queries walk)."""
        return {"field": field, "terms": [{"term": t, "doc_freq": df}
                                          for t, df in engine.terms(field, prefix, limit)]}

    @app.post("/_cache/clear")
    def clear_cache():
        engine.clear_caches()
        return engine.stats()["cache"]

    @app.post("/_cluster/heal")
    def heal():
        """Cluster only: fail over dead primaries, drop unreachable copies, and bring copies that are
        back (or were out of sync) up to date. Also runs periodically when a monitor is started."""
        if not hasattr(engine, "heal"):
            raise ValueError("not a cluster")
        return engine.heal()

    @app.get("/_stats")
    def stats():
        return engine.stats()

    @app.post("/_flush")
    def flush():
        engine.flush()
        return engine.stats()

    @app.post("/_commit")
    def commit():
        try:
            engine.commit()
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {"result": "committed"}

    @app.post("/_forcemerge")
    def force_merge():
        engine.force_merge()
        return engine.stats()

    return app
