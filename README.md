# FraudLens: real-time ad-fraud detection

FraudLens catches bots, click farms and IP-rotating fraud in a live stream of ad clicks. It combines three independent detectors:

1. a **LightGBM** model trained on real ad-click data (TalkingData)
2. an **Isolation Forest** that flags unusual behaviour without labels
3. **graph analysis** (Union-Find + Personalized PageRank) that exposes fraud rings

An **LLM investigator agent** writes a report on each flagged cluster. A verifier checks every number in that report against the database before it's saved.

```
Simulator ──HTTP──► Go ingest ──Kafka──► Python scorer ──Kafka──► Spark Streaming ──► PostgreSQL ──► Grafana
 (users,            (Bloom-filter        (Redis Lua features,     (5-min sliding        ▲   │
  bots, farms)       blocklist)           LightGBM, Count-Min)     windows, Isolation   │   ▼
        ▲                                                          Forest, risk engine) │  Graph job (Union-Find,
        └──────────── Redis blocklist ◄─────────────────────────────────────────────────┘   Personalized PageRank)
                                                                                            LLM agent + verifier
```

**Deploy it for free:** [docs/DEPLOY.md](docs/DEPLOY.md) (one command on an Oracle Cloud Always Free VM).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for every component in detail and [docs/INTERVIEW_PREP.md](docs/INTERVIEW_PREP.md) for likely interview questions.

---

## Results (simulated test set with ground truth, 2,383 IPs, 12% fraudulent)

| Detector | ROC-AUC | PR-AUC | Precision | Recall | F1 | Fraud clicks caught |
|---|---|---|---|---|---|---|
| ML click model (LightGBM) | 0.997 | 0.988 | 0.996 | 0.830 | 0.905 | 94.4% |
| Isolation Forest | 0.644 | 0.184 | 0.165 | 0.146 | 0.155 | 57.1% |
| Graph (Union-Find + PPR) | 0.913 | 0.848 | 1.000 | 0.697 | 0.822 | 27.6% |
| **Fused risk engine** | 0.983 | 0.945 | **0.988** | **0.854** | **0.916** | **95.6%** |

Share of clicks flagged by traffic type: bots 100%, click farms 100%, IP rotators 100%, **stealth bots 26%**, real users 1.2% (false positives).

Integration test against real Redis + PostgreSQL: **5,500 events/s** through the scorer on 2 CPU cores, **zero training/serving skew** (online Redis features matched offline pandas features on all 20,000 test clicks), 100% of blocklisted IPs were truly fraudulent.

**Read these numbers honestly.** They come from simulated traffic, which is easier than the real world. On real TalkingData the click model predicts the proxy label `is_attributed`. Run `python -m ml.train_click_model --data data/raw/train.csv --nrows 5000000` and report that ROC-AUC as your real-data number. The weak spots are worth discussing too: stealth bots are only 26% caught, and the Isolation Forest is weak on its own. Saying so in an interview earns credit.

---

## Quick start A: offline, no Docker (about 2 minutes)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make offline        # or run the three commands below
#   python -m simulator.generate_traffic --out data/raw/sim_train.csv --hours 3 --seed 1
#   python -m simulator.generate_traffic --out data/raw/sim_test.csv --hours 2 --seed 7
#   python -m ml.train_click_model && python -m ml.train_iforest && python -m ml.evaluate_offline
pytest -q tests     # 19 unit tests
```

## Quick start B: full live system

Needs only **Docker Desktop** (with WSL2 on Windows) and your Python venv. The Spark job runs in a container with its own Java 17, so no local Java or Spark is required.

```bash
# 0. once: models + simulated data (see Quick start A)
docker compose -f infra/docker-compose.yml up -d --build                     # Kafka, Redis, Postgres, Prometheus, Grafana, Go ingest
docker compose -f infra/docker-compose.yml --profile spark up -d --build spark   # Spark job (logs: docker logs -f fl-spark)
# then, each in its own terminal with the venv active:
python -m services.scorer                                                    # 1. real-time scorer
python -m graph_job.graph_job                                                # 2. graph job
python -m simulator.generate_traffic --stream http://localhost:8082/events --hours 1   # 3. live traffic
```

---

## Datasets

You don't need to send the data anywhere. Everything runs on your machine.

| Dataset | Where | Used for |
|---|---|---|
| **TalkingData AdTracking** (real, ~185M clicks) | Kaggle → competition `talkingdata-adtracking-fraud-detection` → accept the rules → download. Put `train_sample.csv` or `train.csv` in `data/raw/` | Training the click model on real data |
| **BuzzCity FDMA 2012** (real publisher fraud labels, optional) | Put files in `data/raw/buzzcity/`, then `python -m ml.train_publisher_model --clicks ... --publishers ...` (check the column names with `head`) | Publisher-level fraud model |
| **Simulator** (built in) | `python -m simulator.generate_traffic` | Live stream, attack scenarios, ground-truth evaluation |

`ml.train_click_model` automatically uses TalkingData if it finds it in `data/raw/`, otherwise simulated data. The full `train.csv` is about 7 GB, so start with `--nrows 5000000`.

The label `is_attributed` is a **proxy** (the click led to an install), not confirmed fraud. Simulated labels prove detection only on simulated scenarios.

---

## Project structure

```
fraudlens_core/            shared library
  sketches/                Bloom filter, Count-Min Sketch + heavy hitters, HyperLogLog (from scratch)
  graph/                   Union-Find, Personalized PageRank (from scratch), cluster analysis
  features/                click features (offline pandas + online Redis Lua), window features
  risk.py                  risk engine (fusion + levels)
simulator/                 traffic generator in TalkingData schema (users, bots, rotators, stealth, farms)
ingest/                    Go HTTP service: Bloom-filter blocklist, Kafka producer, metrics
services/scorer.py         real-time scorer (speed layer)
streaming/spark_stream.py  Spark Structured Streaming (windows, anomaly, fusion, sinks)
graph_job/                 periodic graph analysis -> ip_graph_score, clusters
agent/                     LLM investigator, tools, SQL guard, verifier
ml/                        training (click, Isolation Forest, publisher) + offline evaluation
infra/                     docker-compose, SQL schema, Prometheus, Grafana dashboard
scripts/integration_test.py
tests/                     unit tests (sketches, features, agent)
```

## Algorithms and where to find them

| Algorithm / concept | File |
|---|---|
| Bloom filter (double hashing; Go + Python) | `ingest/bloom.go`, `fraudlens_core/sketches/bloom.py` |
| Count-Min Sketch + min-heap top-k | `fraudlens_core/sketches/count_min.py` |
| HyperLogLog (+ Redis PFADD/PFCOUNT, Spark approx_count_distinct) | `fraudlens_core/sketches/hyperloglog.py` |
| Union-Find (path compression + union by rank) | `fraudlens_core/graph/union_find.py` |
| Personalized PageRank (power iteration) | `fraudlens_core/graph/pagerank.py` |
| Causal features, `prev_gap` instead of leaky `next_click` | `fraudlens_core/features/click_features.py` |
| Atomic, idempotent online features (Lua) | `fraudlens_core/features/online_store.py` |
| Sliding windows + watermarks | `streaming/spark_stream.py` |
| LightGBM with class imbalance, time-based split, SHAP | `ml/train_click_model.py` |
| Isolation Forest | `ml/train_iforest.py` |
| Agent tool calling, SQL guardrails, hallucination verifier | `agent/` |

## Key design decisions

- **Speed layer + analytics layer.** Per-click scoring happens in milliseconds (Redis + LightGBM). Window behaviour and graph evidence are computed in Spark and a periodic job, then fed back through the risk score and blocklist.
- **Kafka keyed by IP.** All clicks of one IP go to the same partition, so ordering is preserved and one scorer owns that IP's state.
- **At-least-once + idempotency.** Offsets are committed only after the output is sent. Duplicate events are skipped with a Redis `SET NX` on `event_id`, which gives exactly-once *effects* on the counters.
- **No training/serving skew.** The online Lua features are tested to equal the offline pandas features exactly.
- **Behaviour-only features by default.** Raw IDs don't transfer between datasets. `--use-ids` lets you compare both.
- **LLMs kept out of the hot path.** The agent runs on flagged clusters only. Its SQL is parsed and allow-listed, runs as a read-only DB user, and every number it writes is verified.

## Known limitations (good interview material)

- Simulated data is easier than real traffic, so scores are optimistic.
- Stealth bots (human-like pace on residential IPs) are mostly missed. Next steps would be sequence models or device fingerprint features.
- Fusion weights are hand-set (0.5 / 0.3 / 0.2). A stacking model trained on labelled outcomes would be better.
- Single-node Redis. On Redis Cluster, keys need hash tags `{ip}`.
- TalkingData has no user agent, so graph analysis is only meaningful on the live stream.
