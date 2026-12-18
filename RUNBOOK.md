# Mini Elasticsearch: runbook

Everything you need to install, test, run and operate the project. (`README.md` explains the design and
the query/aggregation/replication semantics; this file is the commands.)

## 0. Requirements
- Python 3.10 or newer (developed and tested on 3.12), `pip`. Nothing else: no database, no JVM.
- Linux or macOS. (Windows is untested; the process launcher uses POSIX signals.)

## 1. Install
```bash
unzip mini-es.zip && cd mini-es
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # numpy, fastapi, uvicorn, httpx
```

## 2. Check that it works
```bash
bash run_tests.sh                    # all 177 tests, ~2 minutes; ends with "ALL TESTS PASSED"
bash run_tests.sh wand hll           # only some (names without test_ / .py)
python3 tests/test_replication.py    # or one file directly
python3 demo.py                      # 10-line tour: indexing, BM25, AND, phrase
```
Test files: `basic segments hnsw hybrid analyzer storage wand hll analytics percentiles api gcpause cluster replication failure_detect raft ha ha_real fst`.
`cluster`, `replication`, `failure_detect` and `ha_real` start real processes on random free ports (needs localhost networking).

## 3. Use it as a Python library
```python
from mini_es import MiniES

es = MiniES(path="./data",                               # omit path = in-memory only
            doc_values={"price": "float", "brand": "keyword", "created": "date"})   # fields for filter/sort/aggs
es.index({"id": 1, "title": "Machine learning", "body": "algorithms that learn", "price": 9.5,
          "brand": "acme", "created": "2025-03-01"})
es.index_many([{"id": 2, "title": "Distributed systems", "body": "coordinate computers", "price": 20.0,
                "brand": "bolt", "created": "2025-04-02"}])

es.search("machine learning", k=5)                       # BM25, OR
es.search("machine learning", operator="and")
es.search('"distributed systems"')                       # phrase
es.search("mach* distrib~1 sys?ems")                     # prefix / fuzzy / wildcard
es.search("systems", filters={"price": {"lt": 50}, "brand": ["acme", "bolt"]}, sort=["price:asc"])
es.aggregate({"by_brand": {"terms": {"field": "brand"}, "aggs": {"avg_price": {"avg": {"field": "price"}}}},
              "uniq": {"cardinality": {"field": "brand"}}}, query="systems")
es.commit()                                              # durable; also on es.close()
```
Hits have `.id .score .source .parts`. With `vector_dim=N` docs may carry a `"vector"`; `es.search("q", vector=[...])` is hybrid.

## 4. Run the HTTP server (one node)
```bash
export MINI_ES_PATH=./data
export MINI_ES_DOC_VALUES="price=float,brand=keyword,created=date"
uvicorn server:app --port 9200          # keep ONE worker: the index lives in this process
```
Then open **http://localhost:9200/ui** for the search page (search, facets, filters, sorting, add and delete documents, sample data).
PowerShell sets variables with `$env:MINI_ES_DOC_VALUES = "..."` instead of `export`; run `py -m uvicorn ...` if `python` is not on PATH.
The page needs the filter fields to be configured through `MINI_ES_DOC_VALUES`; without them it still searches text but shows no filters.
```bash
curl -X PUT  localhost:9200/docs/1 -H 'content-type: application/json' \
  -d '{"title":"Machine learning","body":"algorithms","price":9.5,"brand":"acme","created":"2025-03-01"}'
curl -X POST localhost:9200/_bulk  -H 'content-type: application/json' \
  -d '{"docs":[{"id":"2","title":"Distributed systems","body":"coordinate computers","price":20,"brand":"bolt","created":"2025-04-02"}]}'
curl -X POST localhost:9200/_search -H 'content-type: application/json' -d '{"query":"systems","k":5}'
curl -X POST localhost:9200/_search -H 'content-type: application/json' \
  -d '{"query":"systems","filters":{"price":{"lt":50}},"sort":["price:asc"],"k":5}'
curl -X POST localhost:9200/_search -H 'content-type: application/json' \
  -d '{"k":0,"aggs":{"by_brand":{"terms":{"field":"brand"}},"per_month":{"date_histogram":{"field":"created","calendar_interval":"month"}}}}'
curl "localhost:9200/_terms?field=body&prefix=co"      # browse the term dictionary
curl -X POST localhost:9200/_analyze -H 'content-type: application/json' -d '{"text":"Running shoes","analyzer":"index"}'
curl localhost:9200/_stats
curl -X POST localhost:9200/_commit
```
Endpoints: `PUT/GET/DELETE /docs/{id}`, `POST /_bulk`, `POST /_search` (text, vector, hybrid, filters, sort, `aggs`, `k:0` = aggs only),
`GET /_terms`, `POST /_analyze`, `GET /_stats`, `POST /_flush /_commit /_forcemerge /_cache/clear`, `POST /_cluster/heal` (cluster only).
Vectors: `export MINI_ES_VECTOR_DIM=384`, put `"vector":[...]` in docs, search with `"vector":[...]` (+ `"query"` for hybrid).

## 5. Run a sharded, replicated cluster on one machine
```bash
export MINI_ES_DOC_VALUES="price=float,brand=keyword,created=date"
python -m mini_es.launcher --shards 3 --replicas 2 --data ./cluster-data --port 9200
```
Starts 3 shards x 2 copies = 6 shard processes (it prints each one's URL, pid and data dir), a coordinator API on :9200
(same endpoints as section 4) and a background monitor that fails over and heals. Ctrl-C stops everything gracefully.
Use `--replicas 1` for no replication.

Failure drill (in a second terminal, using the pids it printed):
```bash
curl -X POST localhost:9200/_bulk -H 'content-type: application/json' -d '{"docs":[{"id":"a","title":"hello","body":"world"}]}'
kill -9 <pid of "shard 0 copy 0">                 # crash a primary
curl -X POST localhost:9200/_search -H 'content-type: application/json' -d '{"query":"hello"}'   # still answers
curl -X PUT localhost:9200/docs/b -H 'content-type: application/json' -d '{"title":"hello again","body":"x"}'  # writes fail over
curl localhost:9200/_stats                        # shards[i].replication: primary, term, in_sync, suspect, recent_events
# bring the copy back: same port and data dir as printed, same MINI_ES_DOC_VALUES etc.
MINI_ES_PATH=./cluster-data/shard0 MINI_ES_SHARD_ID=0 MINI_ES_NUM_SHARDS=3 MINI_ES_HOST=127.0.0.1 \
  MINI_ES_PORT=<its port> MINI_ES_HISTORY_OPS=10000 python -m mini_es.shard_server &
curl -X POST localhost:9200/_cluster/heal         # or just wait ~2s for the monitor
```
If every copy of one shard is down, requests touching that shard return HTTP 503 (never partial results).

Hung-node drill (a process that is alive but frozen; detected by the liveness ping, not the 30 s data timeout):
```bash
kill -STOP <pid of "shard 0 copy 0">              # freeze the primary: socket stays open, nothing answers
curl localhost:9200/_stats                        # within a few seconds: shards[0].replication.primary is 1, copy 0 is in "suspect"
kill -CONT <pid>                                  # it wakes up and rejoins as a replica on the next heal pass
```

## 6. Run a cluster across machines
On every shard-copy host (same engine settings everywhere; shard numbering 0..N-1; give copies of one shard the same SHARD_ID):
```bash
MINI_ES_PATH=/var/lib/mini-es MINI_ES_SHARD_ID=0 MINI_ES_NUM_SHARDS=3 \
MINI_ES_HOST=0.0.0.0 MINI_ES_PORT=9301 MINI_ES_HISTORY_OPS=10000 \
MINI_ES_DOC_VALUES="price=float,brand=keyword,created=date" \
python -m mini_es.shard_server
```
On the coordinator host (`,` separates shards, `|` separates the copies of a shard; the first copy starts as primary):
```bash
MINI_ES_SHARDS="http://h1:9301|http://h2:9301,http://h3:9302|http://h4:9302,http://h5:9303|http://h6:9303" \
  uvicorn server_cluster:app --host 0.0.0.0 --port 9200
```
Run exactly ONE `server_cluster.py` coordinator (it is stateless: restarting it rediscovers roles from the shards), or run
several `server_ha.py` coordinators for high availability (next section). There is no authentication or TLS: keep shard ports on
a private network.

### 6b. Highly available coordinators (3 or 5 of them)
Every member gets the same `MINI_ES_NODES` (all members, including itself) and `MINI_ES_SHARDS`, and its own `MINI_ES_NODE_ID`
and a durable `MINI_ES_RAFT_DIR`:
```bash
export MINI_ES_NODES="a=http://h1:9200,b=http://h2:9200,c=http://h3:9200"
export MINI_ES_SHARDS="http://h4:9301|http://h5:9301,http://h6:9302|http://h7:9302"     # as in section 6
# on h1:  MINI_ES_NODE_ID=a MINI_ES_RAFT_DIR=/var/lib/mini-es/raft  uvicorn server_ha:app --host 0.0.0.0 --port 9200
# on h2:  MINI_ES_NODE_ID=b ...same...    on h3:  MINI_ES_NODE_ID=c ...same...
curl -s localhost:9200/_ha/status     # role, term, leader_url, serving (true only on the leader), shards (on the leader)
curl -L -X PUT localhost:9200/docs/1 -d '{"title":"x","body":"y"}' -H 'content-type: application/json'   # -L follows the 307
```
Clients may talk to any member: followers redirect to the leader (use `-L` / follow redirects; a request during an election gets
`503` with `Retry-After: 1`). Drill: `kill -9` the leader's process; within about one election timeout another member reports
`serving: true` and the previous writes are all still there. Restart the killed member (same `MINI_ES_RAFT_DIR`) and it rejoins as
a follower. Do not delete a member's Raft file and restart it with the same id: it would forget its vote and its log, which Raft's
safety depends on (replace a member with a new id only by restarting the whole group with a new `MINI_ES_NODES`).

## 7. Operations
- **Durability**: every write goes to a translog first; `POST /_commit` (or a graceful stop) writes segment files. After `kill -9`
  the translog is replayed on restart. Copying a data dir while the process is stopped is a valid backup.
- **Change the shard count** (fixed per index): build a new cluster and copy:
  ```python
  from mini_es.reindex import reindex; reindex(old_cluster, new_cluster)   # also works into a single MiniES
  ```
- **Wrong-slot protection**: a data dir remembers its shard number; starting it as another shard errors out. A different analyzer,
  `MINI_ES_DOC_VALUES` or vector setting than the index was built with also errors (change them only via a reindex).
- **Troubleshooting**: HTTP 503 -> a shard group is unreachable (`GET /_stats` -> `failed_shards`); "Address already in use" -> pick
  another port; `index was written by an older, incompatible storage format` -> reindex; first queries after a start are slower
  while caches warm; GC/merge dominate bulk-load time (use `/_bulk` in batches of a few hundred docs).

## 8. Configuration (environment variables)
| variable | meaning | default |
|---|---|---|
| `MINI_ES_PATH` | data directory (unset = in-memory) | unset |
| `MINI_ES_FIELDS` | text fields | `title,body` |
| `MINI_ES_BOOSTS` | field boosts, e.g. `title=2` | none |
| `MINI_ES_DOC_VALUES` | typed filter/sort/agg fields: `name=int\|float\|keyword\|date,...` | none |
| `MINI_ES_VECTOR_DIM` / `_FIELD` / `_METRIC` | enable vectors / doc key / `cosine` or `l2` | off / `vector` / `cosine` |
| `MINI_ES_SYNONYMS_FILE` | Solr-style synonyms (applied at query time) | none |
| `MINI_ES_BUFFER_DOCS` | docs per in-memory segment before flush | 1000 |
| `MINI_ES_CACHE_REQUESTS` / `_POSTINGS` | request cache entries / decoded postings per segment | 256 / 200000 |
| `MINI_ES_MAX_BUCKETS` | per-aggregation bucket limit | 65536 |
| `MINI_ES_HISTORY_OPS` | ops kept for replica catch-up (shards) | 0 (launcher: 10000) |
| `MINI_ES_SHARD_ID`, `MINI_ES_NUM_SHARDS`, `MINI_ES_HOST`, `MINI_ES_PORT` | shard process identity and listen address | 0, 1, 127.0.0.1, 9301 |
| `MINI_ES_SHARDS`, `MINI_ES_MIN_IN_SYNC`, `MINI_ES_MONITOR_SECS` | coordinator: shard URLs, min in-sync copies, heal interval | required, 1, 2 |
| `MINI_ES_RPC_TIMEOUT` / `_PROBE_TIMEOUT` / `_SUSPECT_AFTER` | coordinator: seconds for a data call / for the liveness ping / consecutive ping timeouts before a copy is declared dead | 30 / 2 / 2 |
| `MINI_ES_FST`, `MINI_ES_FST_SUFFIX` | `all`, or comma-separated fields: also write an FST per segment for fast fuzzy / leading-`?` wildcard search, and one over reversed terms for `*suffix` wildcards (bigger and slower to write; README has the numbers) | off |
| `MINI_ES_NODE_ID`, `MINI_ES_NODES`, `MINI_ES_RAFT_DIR` | HA coordinator: this member's id, all members as `id=url,...`, where Raft state is kept | required, required, in memory (unsafe) |
| `MINI_ES_ELECTION_MIN` / `_MAX` / `MINI_ES_HEARTBEAT` / `MINI_ES_RAFT_TIMEOUT` | HA coordinator: election timeout range, heartbeat, per-peer Raft RPC timeout (seconds; keep the RPC timeout under half the minimum election timeout) | 1.0 / 2.0 / 0.3 / 0.5 |

## 9. Benchmarks (optional)
```bash
python3 bench_storage.py 12000      # index size vs JSON, prefix/fuzzy speed        (~1 min)
python3 bench_wand.py 12000         # WAND / skip lists / caches                    (~2 min)
python3 bench_analytics.py 30000    # HyperLogLog++ accuracy, aggregation latency   (~1 min)
python3 bench_hnsw.py               # HNSW recall vs ef                             (~1 min)
python3 bench_cluster.py 12000 3    # cluster overhead vs one node (real processes) (~2 min)
```

## 10. Layout
```
mini_es/   engine.py (writes, segments, search) | analyzer.py stemmer.py | index.py segment.py storage.py codec.py terms.py
           postings.py (WAND) | scoring.py topk.py | hnsw.py (vectors) | analytics.py hll.py tdigest.py dates.py (aggregations, percentiles, pipelines)
           shard.py shard_server.py cluster.py routing.py launcher.py reindex.py errors.py (distribution + replication)
           raft.py ha.py (replicated coordinator: Raft, leader lease, committed cluster state)
           fst.py (optional FST dictionary + Levenshtein automaton)   bench_fst.py (FST vs block dictionary)
           api.py config.py gcpause.py
server.py (single node)  server_cluster.py (coordinator)  server_ha.py (HA coordinator)  demo.py  run_tests.sh  tests/  bench_*.py
```
