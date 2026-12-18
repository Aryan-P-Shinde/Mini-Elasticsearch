# Mini Elasticsearch

Segmented hybrid search engine from scratch: analyzer → inverted index → BM25 →
immutable segments + merging → HNSW vectors → RRF hybrid → translog → HTTP API.

## Run
```bash
pip install -r requirements.txt
MINI_ES_PATH=./data MINI_ES_VECTOR_DIM=384 MINI_ES_BOOSTS="title=2" \
  MINI_ES_DOC_VALUES="price=float,year=int,brand=keyword" \
  uvicorn server:app --port 9200          # keep it at ONE worker
```

## Use
```bash
curl -X PUT localhost:9200/docs/1 -H 'content-type: application/json' \
  -d '{"title":"Machine learning","body":"algorithms","vector":[...384 floats...]}'

curl -X POST localhost:9200/_search -H 'content-type: application/json' \
  -d '{"query":"machine learning", "vector":[...], "k":10, "fusion":"rrf"}'
```
Search body: `query` and/or `vector`, `k`, `operator` (or|and), `ef`, `fusion`
(rrf|weighted), `rrf_k`, `window`, `weights` [text, vector]. Hits include `parts`
(bm25 / vector score + rank) so you can see why something ranked where it did.
Other endpoints: `GET/DELETE /docs/{id}`, `POST /_bulk`, `GET /_stats`,
`POST /_flush`, `POST /_commit`, `POST /_forcemerge`.

## Analyzers
Default is the English chain: html_strip → standard tokenizer → lowercase,
asciifolding (Latin only, Devanagari etc. untouched), stop, Porter stem.
Build your own from the parts in `mini_es/analyzer.py`, or use `english_analyzer()`
/ `simple_analyzer()`. The index-time analyzer's config is stored in the manifest;
reopening with a different one raises (reindex needed).

Synonyms (Solr syntax, single words only) go on the *search* analyzer, so they
change without reindexing:
```python
MiniES(analyzer=english_analyzer(),
       search_analyzer=english_analyzer(synonyms=["car, automobile", "tv => television"]))
```
Server: `MINI_ES_SYNONYMS_FILE=synonyms.txt`. Debug with `POST /_analyze`
`{"text": "...", "analyzer": "index" | "search"}`.

## Query syntax
`machine learning` (OR) · `operator: "and"` · `"exact phrase"` · `mach*` prefix ·
`m?chine` / `m*e` wildcard · `machin~1` fuzzy (Levenshtein, `~` alone = AUTO: 0/1/2
edits by length). Prefix/wildcard/fuzzy match the *indexed* (stemmed) terms, like ES,
so with the English analyzer use `run*`, not `runn*`. Browse the dictionary with
`GET /_terms?field=body&prefix=ab`.

## Doc values: filters and sort
Declare typed columns (`int`, `float`, `keyword`, `date`) with `doc_values={...}`, then:
```json
{"query": "widget", "filters": {"price": {"gte": 10, "lt": 50}, "brand": ["acme", "bolt"]},
 "sort": ["price:asc", "_score"]}
```
Filters (AND-combined) apply inside text, vector and hybrid retrieval; omit `query`
for filter-only browsing. Vector filtering uses filtered HNSW traversal, falling back
to an exact scan of the survivors when the filter is very selective. Sort works for
text-only and filter-only queries; missing values sort last.

## Storage format (v3)
`commit()` writes each segment as `seg_NNNNNN.*` files and drops it from RAM; reads
are lazy over mmapped files:
`.dict` front-coded term blocks (32 terms) + sparse block index · `.post` delta+varint
postings in blocks of 128 docs with a skip header (last doc, bytes, max tf, min doc length per block) · `.pos` varint positions · `.norms` · `.fdt/.fdx` zlib-compressed stored
fields (16 docs/chunk) · `.dv` columnar doc values · `.meta.json` written last.
Index files from the old JSON format are rejected (reindex). Orphaned files from
crashes are cleaned up on open. `python3 bench_storage.py` measures it.

## Fast top-K and caches
**Skip lists + block-max WAND.** Postings are stored in blocks with per-block bounds, so an
OR query's top-K is found without scoring every match (`wand_topk` in `postings.py`:
exact results, ties to the lower doc id), and AND queries leapfrog over blocks instead of
decoding whole lists. Both only kick in when they pay off (measured crossover):
`wand_min_postings_per_k=500`, `skip_min_postings=4000`; set both to 0 to force them,
`use_wand=False` to disable. Phrase and OR+sort queries still score exhaustively.

**Caches** (all keep results identical, none need manual invalidation):
- request cache (`cache_requests=256`): whole results, cleared by any write/delete/merge or
  `search_analyzer` change; errors are never cached; callers get their own `Hit` objects
- decoded postings blocks per segment (`cache_postings=200000` postings), LRU
- filter masks per sealed segment (`cache_masks=32`); tombstones are never baked into them
`GET /_stats` -> `cache`; `POST /_cache/clear` drops them. `python3 bench_wand.py` measures it.

## Aggregations
`POST /_search` takes ES-style `aggs` (use `"k": 0` for aggregations only); they run over **all** docs
matching the text query + filters, not just the top-k, and can be nested.
```json
{"k": 0, "filters": {"created": {"gte": "2025-01-01"}},
 "aggs": {"by_brand": {"terms": {"field": "brand", "size": 5, "order": {"avg_price": "desc"}},
                       "aggs": {"avg_price": {"avg": {"field": "price"}}}},
          "per_month": {"date_histogram": {"field": "created", "calendar_interval": "month"}},
          "users": {"cardinality": {"field": "user"}}}}
```
Metrics: `sum avg min max stats value_count cardinality percentiles percentile_ranks`. Buckets: `terms` (size, order by `_count`/`_key`/a
single-value sub-agg, min_doc_count), `histogram` (interval, offset, min_doc_count; gaps filled when 0),
`date_histogram` (`calendar_interval` minute..year, weeks start Monday, or `fixed_interval` like `90m`),
`range` (overlapping `[from, to)` buckets). `date` fields take ISO-8601 strings, `datetime`s or epoch millis
(UTC; stored as int64). In Python: `engine.aggregate(aggs, query=..., filters=...)`.

**Percentiles** (`percentiles` with `percents` and `compression`, `percentile_ranks` with `values`) use a mergeable t-digest
(`tdigest.py`): exact while a digest holds up to 20 x compression values (2000 at the default 100), after that rank error is
about half a centroid's mass (under 1% at the median, a few hundredths of a percent at p99). Merged digests are not
order-independent above that size (inherent to t-digest), so tests check the error bound there and equality below it.

**Pipeline aggregations** post-process finalized results, so the coordinator computes them once: `cumulative_sum` and
`derivative` go inside a `histogram`/`date_histogram` and add a value to every bucket; `sum_bucket avg_bucket min_bucket
max_bucket stats_bucket` go beside a bucket aggregation. `buckets_path` is `metric`, `stats.avg`, `pct[99.0]` or `_count`
inside a bucket, and `bucket_agg>metric` (nested: `a>b>metric`) for sibling pipelines. Missing values are skipped
(`gap_policy: skip`); `min_bucket`/`max_bucket` also return the `keys` that hit the value.
```json
{"k": 0, "aggs": {"per_month": {"date_histogram": {"field": "created", "calendar_interval": "month"},
                                "aggs": {"sales": {"sum": {"field": "price"}}, "p99": {"percentiles": {"field": "price", "percents": [99]}},
                                         "running": {"cumulative_sum": {"buckets_path": "sales"}}}},
          "best_month": {"max_bucket": {"buckets_path": "per_month>sales"}}}}
```

Every aggregation is `collect` per segment -> `merge` -> `finalize`, so results don't depend on how docs
are split across segments, and the partials are plain data a shard layer can ship and merge.
**`cardinality` is HyperLogLog++-style** (`hll.py`): exact below `precision_threshold` (default 3000),
dense registers above it (~0.8% error at the default, p=14), exactly mergeable. One deliberate deviation:
instead of Google's empirical bias-correction tables, the dense estimator is Ertl's improved estimator
(no tables needed; accuracy checked in `tests/test_hll.py`). Limits: `terms` is exact, so a field with
more than `max_buckets` (65536) distinct values errors instead of truncating; no aggregations with
vector queries yet; no `bucket_script`/`bucket_sort`/moving-average pipelines.

## Distributed: shards over HTTP
```
 client -> coordinator (Cluster, serves the same API) --HTTP/JSON--> shard 0   (one MiniES each,
                       |  route: hash(id) % N                   \-> shard 1    own data dir,
                       |  search: [DFS stats] -> query -> fetch  \-> shard 2    own process)
```
```bash
python -m mini_es.launcher --shards 3 --data ./data --port 9200    # 3 shard processes + coordinator API
# or by hand: one `python -m mini_es.shard_server` per shard (MINI_ES_SHARD_ID / MINI_ES_NUM_SHARDS /
# MINI_ES_PORT / MINI_ES_PATH + identical engine settings), then
MINI_ES_SHARDS="http://h1:9301,http://h2:9302,http://h3:9303" uvicorn server_cluster:app --port 9200
```
- **Search** = query phase (every shard returns ids + scores, no sources) -> global top-k merge -> fetch phase
  (sources for the winners only). `search_type` `dfs_query_then_fetch` (default) first pools term statistics
  across shards so BM25 scores equal a single index's; `query_then_fetch` skips that round trip but scores each
  shard against its own stats (ranking can drift when shards are skewed; a test demonstrates it).
- Hybrid: each shard returns its text and vector lists separately; the coordinator merges each, then fuses (RRF).
- Aggregations: shards return mergeable partials (HLL sketches included); the coordinator merges and finalizes.
- **Failures are loud**: if any shard can't answer, the request fails (HTTP 503), never silently partial.
  `/_stats` reports unreachable shards. Bulk validates on every shard first, so bad input applies nothing anywhere.
- Safety: the shard count is fixed for an index (changing it re-routes ids: reindex); each shard's data dir records
  its slot (`shard.json`) and refuses to start in another; the coordinator verifies slot numbers and that all shards
  are configured identically.
- Docs deleted between the query and fetch phases are dropped from the result. `terms` aggregations ship every
  bucket (exact, bounded by `max_buckets`; no `shard_size` pruning). With one CPU core shards can't run in parallel:
  `python3 bench_cluster.py` measures the overhead on whatever machine you have.

## Replication and failover
`python -m mini_es.launcher --shards 3 --replicas 2 --data ./data` (or `Cluster([[copy, copy], [copy, copy], ...])`).
- **Writes**: the shard's primary applies the op and numbers it (sequence number + primary term); the coordinator forwards
  the numbered ops to every in-sync replica; the client is acked when ALL in-sync copies have it. A replica that can't be
  reached is dropped from the in-sync set *before* the ack, so an acknowledged write is on every copy that may be promoted.
  `min_in_sync_copies=N` refuses writes (before applying) when fewer copies are in sync.
- **Reads** go to any in-sync copy: one copy per shard per request (all search phases hit the same copy), rotating across
  requests, failing over on error.
- **Failover**: primary unreachable -> promote the in-sync copy with the highest sequence number at a higher term (a deposed
  primary is fenced: shards refuse ops from older terms), bring the other in-sync copies level. **Never promotes an
  out-of-sync copy**: with no in-sync copy left the shard is unavailable rather than silently losing acknowledged writes.
- **Healing** (`POST /_cluster/heal`, or `cluster.start_monitor(2.0)`, which the launcher enables): fails over dead primaries,
  drops dead replicas, rejoins returning copies by replaying the primary's op log when the histories agree, otherwise a full
  copy (docs + embeddings; writes to that one shard wait meanwhile). Ops are retained for catch-up per
  `MINI_ES_HISTORY_OPS` (launcher default 10000; engine default 0 = a 1024-op in-memory window only).
- **A single coordinator is stateless**: on start it rediscovers roles from the copies (highest term, then sequence number),
  so restarting it is safe, but it is a single point of failure and two of them could fail over differently. For a coordinator
  that survives failures see *High-availability coordinators* below.
- **Hung-node detection**: every copy is pinged (`ping`, which takes no engine lock, so a node that is merely busy merging still
  answers) each heal pass, all concurrently. Connection refused = dead at once. A ping that only *times out* marks the copy
  *suspect* and must repeat `suspect_after` times (default 2) before failover, so a hiccup doesn't cause one. Suspect copies are
  read last, skipped by elections, and dropped from the in-sync set *before* a write is acked instead of being waited on; a write
  to a suspected primary fails over immediately. With the monitor at 2 s and a 2 s probe timeout a frozen primary is replaced in
  about 5-8 s (measured 2.3 s with a 0.4 s monitor and 0.7 s probe) rather than after the 30 s data-call timeout.
  Remaining gap: the *first* data call to a copy that freezes between two probes still waits out the data timeout
  (`MINI_ES_RPC_TIMEOUT`).
- Caveats: writes to one shard are serialized by the coordinator. If a write is applied on the primary but fewer than
  `min_in_sync_copies` remain, the call errors AFTER applying; ops applied but never acknowledged can survive a failover
  (a failed request may have taken effect). `reindex(old_cluster, new_cluster)` copies everything into a cluster with a
  different shard count (the only way to reshard).
- Opt-in FSTs for fuzzy and wildcard expansion: see *FST term dictionary* below.

## Search page
`GET /ui` serves a single-file search interface (`mini_es/ui/index.html`, no build step, no external libraries) and `/ui/legal` its draft Terms and Privacy pages. It builds its filters, facets and sort options from the server's `doc_values` schema, so it works against any index and against the cluster coordinators. `tests/ui/` has a jsdom end-to-end script (needs Node).

## FST term dictionary (optional, per field)
`fst.py` builds a minimal acyclic automaton over a segment's sorted dictionary (Daciuk et al.: prefixes AND suffixes shared; each
edge also carries the count of terms before it, so a term maps to its ordinal and back). Fuzzy and wildcard queries become a walk of
this automaton intersected with a memoised Levenshtein automaton / an NFA, visiting only paths that can still match; everything is
UTF-8 aware (edit distance counts characters, not bytes). Settings:

* `MiniES(fst_fields=True | ["body"])` / `MINI_ES_FST=all|title,body`: each new or merged segment also writes a `.fst` file with an
  FST of the field's terms, used for **fuzzy** queries and wildcards that **start with `?`**.
* `MiniES(fst_suffix_fields=...)` / `MINI_ES_FST_SUFFIX=all|fields`: additionally an FST over the *reversed* terms, used for
  **`*suffix`** wildcards with a literal suffix of at least 3 characters (the reversed pattern then has a literal prefix to seek to).
  It enumerates every match and sorts them to return exactly what the forward scan would (the first `max_expansions` in sorted order),
  which is why very short suffixes (`*s`) are left to the scan.

On disk an FST is byte-plane-shuffled and deflated (`build(..., compress=True)`): 310k terms take **1.86 MB (6 B/term), smaller than
the 2.2 MB front-coded dictionary**, and are inflated in ~37 ms on the first fuzzy/wildcard query of a segment (the fixed-width form
is 8.7 MB, 28 B/term, and opens with zero copy; a varint form would be ~3.8 MB but needs per-edge parsing, so I did not build it).
The inflated copy lives in RAM, not in mmap'ed page cache. Segments written before, and the in-memory buffer, keep using the block
dictionary, so this can be switched on for an existing index.

Measured with `python3 bench_fst.py` against the real on-disk dictionary on a 310k-term vocabulary (every distinct word, identifier
and typo found in Python's own sources and docs; harsher than an English word list). Identical results are asserted for every query.

| operation | block dictionary | FST | |
|---|---|---|---|
| fuzzy (AUTO, d=1, d=2, with `prefix_length`) | 85-578 ms | 3-41 ms | **6-27x faster** (4-22x already at 20k terms) |
| wildcard starting with `?` (no literal prefix) | 383-517 ms | 2.9-3.3 ms | **120-180x** (34x at 20k terms) |
| wildcard `*suffix` (reversed FST) | 398 ms | 5.7 ms | **70x** (63x at 80k terms) |
| exact lookup, random terms | 52 us | 4.4 us | 12x (cold block decode); *slower* for a few hot terms (0.6 vs 3.7 us, the block cache wins) |
| prefix (2-3 chars) and wildcard with a literal prefix | 0.1-2 ms | 0.2-4 ms | **1.5-2.5x slower** |
| wildcard starting with `*` and no usable suffix | 132-177 ms | 293-349 ms | 2x slower |
| open a segment's dictionary | 8-16 ms | 74 us raw / 37 ms compressed | |
| build | | 2.7 s for 310k terms | about 3x the cost of writing the rest of that dictionary |

The engine uses an FST **only where it wins** (fuzzy, `?`-leading and `*suffix` wildcards). Prefix queries are deliberately **not**
FST-backed and cannot be: the block dictionary answers one with a single bisect and then a sequential read of exactly the terms
wanted, which is already optimal, and walking an automaton in Python costs more per term. Exact lookups, df and posting offsets also
stay on the block dictionary (the FST stores only the terms).
End to end on an 80k-term index, identical results in all three modes:

| mode | index+commit | segment files | `word~` | `?ab*` | `*ing` etc. |
|---|---|---|---|---|---|
| default | 0.62 s | 1.7 MB | 210 ms | 248 ms | 307 ms |
| `fst_fields` | 1.72 s | 2.3 MB | 28 ms (7.4x) | 12 ms (21x) | 317 ms |
| `+ fst_suffix_fields` | 2.62 s | 2.9 MB | 25 ms (8.6x) | 10 ms (26x) | 62 ms (4.9x) |

(The end-to-end gains are smaller than the dictionary-level ones because the query still scores the expanded terms' postings.) The
price is a 2.8-4.2x slower segment write and 35-70% more disk, so both are off by default: enable them for fields with large
vocabularies where fuzzy or wildcard search matters. Independent of the FST, the plain scan's fuzzy matching now steps a memoised
Levenshtein automaton (a dict lookup per character instead of a DP row), about 1.5x faster for free (`fuzzy_terms_dp` keeps the old
version as the test reference). Not done: FST-backed *incremental* updates (an FST is rebuilt whenever a segment is written or merged).

## High-availability coordinators (Raft)
Run 3 (or 5) `server_ha.py` coordinators instead of one `server_cluster.py`. They elect a leader with Raft (`raft.py`); only
the *ready* leader serves and acts on shards, followers answer with a `307` redirect to it (clients must follow redirects;
`GET /_ha/status` shows who leads). Losing a minority of coordinators costs only the election time (about one election timeout;
1.0 s measured with real processes at timeouts of 0.8-1.6 s).

What Raft replicates is the **cluster state**: per shard, the primary, its term and the in-sync set. That is the part a
replacement coordinator cannot rediscover safely: a copy dropped from the in-sync set missed acknowledged writes, but nothing on
the copy says so, and if its siblings are down a coordinator that merely rediscovered would promote it and silently lose those
writes (`test_ha` demonstrates exactly that with a plain `Cluster`). With the committed state the shard is *unavailable*
instead, and recovers with every acknowledged write once a real in-sync copy returns. Two ordering rules make this sound:
a shrink of the in-sync set is committed **before** the write that caused it is acknowledged; a growth only **after** the copy
really is in sync. A promotion that the old leader made but never recorded is reconciled by re-electing among the committed
in-sync copies under a higher term.

Raft details: pre-vote (a node that was cut off cannot disrupt a healthy leader when it returns), leader stickiness
(nobody votes against a leader heard from within the minimum election timeout), check-quorum (a leader that reaches no majority
steps down), snapshots/log compaction, and persistence of term, vote and log (`fsync` + atomic rename). A **leader lease**
(0.6 x the minimum election timeout, measured from when a heartbeat was sent) is checked before every read, at the start of
every write and again before the write is acknowledged, so a partitioned old leader stops answering before any rival can be
elected. The lease assumes clocks run at about the same *rate* (not that they agree); the tests include a chaos run with
random partitions, crashes and restarts that checks election safety, at most one valid lease at any instant, state-machine
agreement and that no acknowledged command is lost.

Limits: the coordinator set is fixed at start (no membership changes), Raft state must live on disk
(`MINI_ES_RAFT_DIR`; in memory it is not safe across restarts), and a peer RPC that hangs delays a heartbeat round by its
timeout, so keep `MINI_ES_RAFT_TIMEOUT` well under half of `MINI_ES_ELECTION_MIN`. The shards themselves are not replicated
by Raft (that is the primary/replica scheme above); Raft only decides who is allowed to coordinate them.

## Tests
```bash
for t in basic segments hnsw hybrid analyzer storage wand hll analytics percentiles api gcpause cluster replication failure_detect raft ha ha_real fst; do python3 tests/test_$t.py; done
```
