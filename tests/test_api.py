import os, sys, shutil, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fastapi.testclient import TestClient
from mini_es import MiniES
from mini_es.api import create_app

DIM = 4


def client(**kw):
    return TestClient(create_app(MiniES(vector_dim=DIM, boosts={"title": 2.0}, **kw)))


def test_crud_and_search():
    with client() as c:
        r = c.put("/docs/1", json={"title": "Machine learning", "body": "algorithms", "vector": [1, 0, 0, 0]})
        assert r.json() == {"id": "1", "result": "created"}
        r = c.put("/docs/1", json={"title": "Machine learning v2", "body": "algorithms", "vector": [1, 0, 0, 0]})
        assert r.json()["result"] == "updated"
        c.put("/docs/2", json={"title": "Distributed systems", "body": "coordinate computers", "vector": [0, 1, 0, 0]})
        g = c.get("/docs/1").json()
        assert g["found"] and g["source"]["title"] == "Machine learning v2" and "vector" not in g["source"]
        assert c.get("/docs/nope").status_code == 404

        hits = c.post("/_search", json={"query": "distributed"}).json()["hits"]
        assert [h["id"] for h in hits] == ["2"]
        hits = c.post("/_search", json={"vector": [0.9, 0.1, 0, 0], "k": 1}).json()["hits"]
        assert hits[0]["id"] == "1"
        res = c.post("/_search", json={"query": "distributed", "vector": [1, 0, 0, 0]}).json()
        assert {h["id"] for h in res["hits"]} == {"1", "2"} and "took_ms" in res

        assert c.delete("/docs/2").json()["result"] == "deleted"
        assert c.delete("/docs/2").status_code == 404
        assert c.post("/_search", json={"query": "distributed"}).json()["hits"] == []


def test_bulk_stats_ops():
    with client(max_buffered_docs=3, merge_factor=99) as c:
        docs = [{"id": i, "title": f"doc {i}", "body": "common text", "vector": [1, i, 0, 0]} for i in range(10)]
        assert c.post("/_bulk", json={"docs": docs}).json() == {"created": 10, "updated": 0}
        assert c.post("/_bulk", json={"docs": docs[:2]}).json() == {"created": 0, "updated": 2}
        st = c.get("/_stats").json()
        assert st["live_docs"] == 10 and len(st["segments"]) >= 3
        assert len(c.post("/_forcemerge").json()["segments"]) == 1
        assert c.post("/_commit").status_code == 400      # in-memory engine has no path


def test_validation_errors():
    with client() as c:
        assert c.post("/_search", json={}).status_code == 400
        assert c.post("/_search", json={"vector": [1, 2]}).status_code == 400
        assert c.put("/docs/1", json={"title": "x", "vector": [1, 2]}).status_code == 400
        assert c.post("/_search", json={"query": "x", "k": -1}).status_code == 422
        assert c.post("/_bulk", json={"docs": [{"title": "no id"}]}).status_code == 400


def test_persistence_via_api_lifecycle():
    d = tempfile.mkdtemp()
    try:
        with client(path=d) as c:
            c.put("/docs/a", json={"title": "persist me", "body": "b", "vector": [0, 0, 1, 0]})
            c.post("/_commit")
            c.put("/docs/b", json={"title": "after commit", "body": "b", "vector": [0, 0, 0, 1]})
        with client(path=d) as c2:                          # restart
            assert c2.get("/docs/a").status_code == 200 and c2.get("/docs/b").status_code == 200
            assert c2.post("/_search", json={"vector": [0, 0, 0, 1], "k": 1}).json()["hits"][0]["id"] == "b"
    finally:
        shutil.rmtree(d)


def test_filters_sort_terms_via_api():
    eng = MiniES(doc_values={"price": "float", "brand": "keyword"}, max_buffered_docs=4, merge_factor=99)
    with TestClient(create_app(eng)) as c:
        docs = [{"id": i, "title": f"widget {i}", "body": "gadget", "price": float(10 * (i % 5)), "brand": "ab"[i % 2]}
                for i in range(10)]
        assert c.post("/_bulk", json={"docs": docs}).json()["created"] == 10
        r = c.post("/_search", json={"query": "widget", "k": 20, "filters": {"price": {"gte": 20}, "brand": "a"},
                                     "sort": ["price:desc"]}).json()
        got = [(h["id"], h["source"]["price"]) for h in r["hits"]]
        assert got == [("4", 40.0), ("8", 30.0), ("2", 20.0)]       # brand a, price >= 20, price desc
        only = c.post("/_search", json={"filters": {"brand": "b"}, "sort": ["price:asc"], "k": 3}).json()
        assert [h["id"] for h in only["hits"]] == ["5", "1", "7"]   # filter-only: prices 0, 10, 20
        assert c.post("/_search", json={"query": "widget", "filters": {"nope": 1}}).status_code == 400
        terms = c.get("/_terms", params={"field": "title", "prefix": "wid", "limit": 5}).json()["terms"]
        assert terms == [{"term": "widget", "doc_freq": 10}]
        assert c.get("/_terms", params={"field": "nope"}).status_code == 400
        assert c.post("/_search", json={"query": "widg*", "k": 20}).json()["total"] == 10
        assert c.post("/_search", json={"query": "gadgit~1", "k": 20}).json()["total"] == 10


def test_cache_stats_and_clear_via_api():
    with client(max_buffered_docs=50) as c:
        c.post("/_bulk", json={"docs": [{"id": i, "title": f"widget {i}", "body": "gadget", "vector": [1, i, 0, 0]}
                                        for i in range(10)]})
        body = {"query": "widget", "k": 3}
        first = c.post("/_search", json=body).json()["hits"]
        second = c.post("/_search", json=body).json()["hits"]
        assert first == second
        cache = c.get("/_stats").json()["cache"]
        assert cache["request"]["hits"] == 1 and cache["request"]["entries"] == 1
        cleared = c.post("/_cache/clear").json()
        assert cleared["request"]["entries"] == 0
        c.put("/docs/99", json={"title": "widget extra", "body": "x", "vector": [0, 0, 1, 0]})
        assert c.post("/_search", json={"query": "extra"}).json()["hits"][0]["id"] == "99"   # writes bust the cache


def test_aggregations_via_api():
    eng = MiniES(vector_dim=DIM, doc_values={"price": "float", "brand": "keyword", "created": "date"},
                 max_buffered_docs=6, merge_factor=99)
    with TestClient(create_app(eng)) as c:
        docs = [{"id": i, "title": f"widget {i % 3}", "body": "gadget", "price": float(10 * (i % 5)),
                 "brand": "ab"[i % 2], "created": f"2025-0{1 + i % 4}-15T12:00:00Z", "vector": [1, i, 0, 0]}
                for i in range(20)]
        assert c.post("/_bulk", json={"docs": docs}).json()["created"] == 20
        aggs = {"by_brand": {"terms": {"field": "brand"}, "aggs": {"avg_price": {"avg": {"field": "price"}}}},
                "uniq_price": {"cardinality": {"field": "price"}},
                "per_month": {"date_histogram": {"field": "created", "calendar_interval": "month"}}}
        r = c.post("/_search", json={"k": 0, "aggs": aggs}).json()
        assert r["hits"] == [] and r["total"] == 0                                   # k=0: aggregations only
        by = {b["key"]: b for b in r["aggregations"]["by_brand"]["buckets"]}
        for brand, par in (("a", 0), ("b", 1)):
            prices = [d["price"] for d in docs if d["brand"] == brand]
            assert by[brand]["doc_count"] == 10
            assert abs(by[brand]["avg_price"]["value"] - sum(prices) / len(prices)) < 1e-9
        assert r["aggregations"]["uniq_price"] == {"value": 5}
        months = r["aggregations"]["per_month"]["buckets"]
        assert [b["key_as_string"] for b in months] == [f"2025-0{m}-01T00:00:00.000Z" for m in (1, 2, 3, 4)]
        assert [b["doc_count"] for b in months] == [5, 5, 5, 5]
        both = c.post("/_search", json={"query": "widget", "k": 2, "aggs": {"n": {"value_count": {"field": "price"}}}}).json()
        assert len(both["hits"]) == 2 and both["aggregations"]["n"]["value"] == 20    # aggs cover ALL matches
        dated = c.post("/_search", json={"k": 0, "filters": {"created": {"gte": "2025-03-01"}},
                                         "aggs": {"n": {"value_count": {"field": "price"}}}}).json()
        assert dated["aggregations"]["n"]["value"] == 10                              # ISO date filter via the API
        bad = c.post("/_search", json={"k": 0, "aggs": {"x": {"nope": {"field": "price"}}}})
        assert bad.status_code == 400 and "unknown aggregation type" in bad.json()["error"]
        vec = c.post("/_search", json={"vector": [1, 0, 0, 0], "aggs": {"n": {"value_count": {"field": "price"}}}})
        assert vec.status_code == 400 and "vector" in vec.json()["error"]
        plain = c.post("/_search", json={"query": "widget", "k": 0}).json()      # k=0 without aggs is valid too
        assert plain["hits"] == [] and plain["total"] == 0 and "aggregations" not in plain


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
