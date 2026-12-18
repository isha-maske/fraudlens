# FraudLens architecture

## 1. Flow of one click

1. **Simulator** sends a batch of click events (JSON) to `POST /events`.
2. **Go ingest** validates each event and checks the IP against the **Bloom filter** (rebuilt from the Redis set `blocklist:ip` every 10 s, then swapped in with an atomic pointer). Blocked IPs are dropped here. Every other event gets an `event_id` and `ingest_ts` and goes to Kafka topic **`clicks`**, **keyed by IP**.
3. **Scorer** (Kafka consumer group `fraudlens-scorer`) polls up to 500 events and, for each one, runs **one Lua script** in Redis. In one atomic round trip that script:
   - skips the event if its `event_id` was already seen (idempotency)
   - increments hour-bucket counters (`INCR`)
   - updates distinct counts (`PFADD` / `PFCOUNT`, i.e. HyperLogLog)
   - reads and sets the last-click time → `prev_gap`
   - updates running gap stats (n, sum, sum of squares) → mean, std, **coefficient of variation**

   The batch then goes through **LightGBM** → `p_genuine` → `ml_risk`. A Count-Min Sketch + min-heap tracks the top-20 busiest IPs. Results are published to **`scored-clicks`** (keyed by IP), and only then are offsets committed.
4. **Spark Structured Streaming** reads `scored-clicks` with a **2-minute watermark** and runs two queries:
   - **Windows:** 5-minute windows sliding every 1 minute, grouped by IP → behaviour features → **Isolation Forest** anomaly → reads `ip_graph_score` → **risk engine** `0.5·ML + 0.3·anomaly + 0.2·graph` → upsert `ip_risk`. High-risk IPs with ≥ 20 events go into `alerts` and the Redis blocklist (which feeds back to step 2).
   - **Edges:** 5-minute tumbling windows of IP ↔ device_key counts → upsert `edges`.
5. **Graph job** (every 2 min) reads the last 30 minutes of edges and runs **Union-Find** to find clusters. A cluster is flagged as a **farm** at ≥ 20 devices and ≥ 8 devices per IP, or as **IP rotation** when one device appears on ≥ 10 IPs. **Personalized PageRank** is seeded from IPs that are already risky by ML + anomaly. Results go to `ip_graph_score` and `clusters` / `cluster_members`.
6. **LLM agent** (on demand) investigates a flagged cluster with tools (`get_cluster_stats`, `get_ip_history`, `run_sql`). The **verifier** checks every number, and the report is saved with status `verified` or `needs_review`.
7. **Grafana** shows high-risk IPs, alerts, clusters, ingest rate, blocked traffic and p50/p99 latency.

## 2. Data contracts

**`clicks` (Kafka, key = ip)**
`{ip, app, device, os, channel, click_time "YYYY-MM-DD HH:MM:SS", user_agent, event_id, ingest_ts}`

**`scored-clicks` (Kafka, key = ip)**
`clicks` fields + `{prev_gap, gap_cv, ip_cnt, p_genuine, ml_risk}`

**PostgreSQL:** `ip_risk` (PK ip + window_start), `edges`, `ip_graph_score`, `clusters`, `cluster_members`, `alerts` (unique ip + window_start), `reports`. Role `fraud_reader` is SELECT-only, with a 3 s statement timeout.

## 3. Models

| Model | Input | Output | Trained by |
|---|---|---|---|
| LightGBM click model | 13 causal behaviour features (+ optional ids) | P(genuine) → ml_risk = 1 − min(1, p / p_ref) | `ml/train_click_model.py` |
| Isolation Forest | 8 IP-window features | anomaly scaled between the median (0) and 99th percentile (1) | `ml/train_iforest.py` |
| Publisher LightGBM (optional) | Per-publisher aggregates (BuzzCity) | P(fraud publisher), 5-fold CV | `ml/train_publisher_model.py` |
| LLM (Ollama llama3.1 / qwen2.5) | Tool results | JSON report | none (prompted) |

Click features: `ip_cnt, ip_app_cnt, ip_app_os_cnt, ip_dev_os_cnt` (hour bucket), `ip_nu_app, ip_nu_channel, ip_nu_device` (distinct, hour bucket), `prev_gap`, `gap_n, gap_mean, gap_std, gap_cv` (per ip+app+device+os), `hour`.

Window features: `events, uniq_devices, uniq_apps, uniq_channels, uniq_uas, fast_repeat_frac (gap ≤ 2 s), mean_gap_cv, devices_per_event`.

## 4. Failure handling

| Failure | Behaviour |
|---|---|
| Scorer crashes | Uncommitted offsets are re-delivered. Duplicates are skipped by `event_id`, so counters stay correct. |
| Redis down at ingest | The blocklist refresh fails and the old Bloom filter is kept (fail-open for traffic). |
| Kafka write fails | Ingest returns 503, so the client can retry. |
| Late events | Accepted for up to 2 minutes (watermark), dropped after that. |
| Spark restart | Resumes from checkpoints in `/tmp/fraudlens/checkpoints`. Upserts make replays safe. |
| LLM invents a number | The verifier marks the report `needs_review` and lists the problems. |
| LLM writes dangerous SQL | sqlglot guard (single SELECT, allow-listed tables, LIMIT) + read-only DB role. |

## 5. Scaling to production

- Kafka: more partitions, so more scorer instances in the same consumer group. Replication factor 3.
- Redis Cluster with `{ip}` hash tags. Shorter TTLs, or move to a feature store.
- Spark on a cluster (or Flink for lower latency). State store on RocksDB.
- Graph: GraphFrames on Spark, or a graph database, for millions of nodes.
- Model: scheduled retraining, drift monitoring on feature distributions, shadow deployment of new models.
