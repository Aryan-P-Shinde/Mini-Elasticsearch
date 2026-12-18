import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_es import MiniES, Analyzer


def make():
    es = MiniES(boosts={"title": 2.0})
    es.index({"id": 1, "title": "Machine learning algorithms", "body": "algorithms that learn from data"})
    es.index({"id": 2, "title": "Machine learning systems", "body": "building production systems for machine learning"})
    es.index({"id": 3, "title": "Distributed systems", "body": "Distributed systems coordinate multiple computers"})
    return es


def test_analyzer():
    toks = [t for t, _ in Analyzer().analyze("Distributed systems coordinate the algorithms!")]
    assert toks == ["distribut", "system", "coordin", "algorithm"], toks


def test_or_ranking():
    ids = [h.id for h in make().search("distributed systems")]
    assert ids[0] == 3 and set(ids) == {2, 3}, ids


def test_and():
    ids = [h.id for h in make().search("machine algorithms", operator="and")]
    assert ids == [1], ids


def test_phrase():
    es = make()
    assert {h.id for h in es.search('"learning systems"')} == {2}
    assert {h.id for h in es.search('"systems learning"')} == set()


def test_update_delete():
    es = make()
    es.index({"id": 3, "title": "Quantum computing", "body": "qubits"})
    assert [h.id for h in es.search("distributed")] == []
    assert es.get(3)["title"] == "Quantum computing"
    assert es.delete(1) and not es.delete(1)
    assert all(h.id != 1 for h in es.search("algorithms"))


def test_topk():
    es = MiniES()
    for i in range(500):
        es.index({"id": i, "title": "t", "body": "foo " * (i % 7) + "bar"})
    res = es.search("foo", k=5)
    assert len(res) == 5 and res == sorted(res, key=lambda h: -h.score)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
