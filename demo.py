from mini_es import MiniES

es = MiniES(boosts={"title": 2.0})
docs = [
    (1, "Machine learning algorithms", "Algorithms that learn patterns from data."),
    (2, "Machine learning systems", "Building production systems for machine learning."),
    (3, "Distributed systems", "Distributed systems coordinate multiple computers."),
]
for i, t, b in docs:
    es.index({"id": i, "title": t, "body": b})

for q, kw in [("distributed systems", {}), ("machine learning", {"operator": "and"}), ('"learning systems"', {})]:
    print(f"\n>>> {q} {kw}")
    for h in es.search(q, **kw):
        print(f"  {h.score:6.3f}  [{h.id}] {h.source['title']}")
