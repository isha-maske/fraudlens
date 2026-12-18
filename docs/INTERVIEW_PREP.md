# Interview prep: questions this project invites

## Explaining the project (practise saying this in 60 seconds)
FraudLens is a real-time ad-fraud detection pipeline. A Go service ingests clicks, drops blocklisted IPs with a Bloom filter, and writes to Kafka keyed by IP. A Python scorer computes features in Redis with one atomic Lua script per click and scores them with LightGBM trained on TalkingData. Spark Structured Streaming aggregates 5-minute sliding windows per IP, adds an Isolation Forest anomaly score and a graph score from Union-Find and Personalized PageRank, then fuses them into a risk score. High-risk IPs feed back into the blocklist. An LLM agent writes reports on flagged clusters, and a verifier checks every number against the database.

## Data structures and algorithms
- **Bloom filter:** false positives yes, false negatives never. Sizing: m = −n·ln p / (ln 2)², k = (m/n)·ln 2. No deletes, so I rebuild it and swap atomically. Double hashing gives k positions from 2 hashes.
- **Count-Min Sketch:** why take the minimum? Collisions only add counts, so the minimum is the tightest estimate. Width e/ε, depth ln(1/δ). Error ≤ ε·N with probability 1−δ.
- **HyperLogLog:** counts leading zeros in hashes. Error ≈ 1.04/√m. Registers can be merged with a max.
- **Union-Find:** path compression + union by rank gives O(α(n)) amortised. Why not BFS? Both work. Union-Find is incremental and simple when edges arrive in a stream.
- **Personalized PageRank:** restart probability on seed nodes. Why seed from ML + anomaly and not from labels? Seeding from labels would leak ground truth.
- **Top-k with a min-heap:** O(log k) per update, smallest of the top-k is at the root.

## ML
- Why is `next_click` leaky in real time, and why does `prev_gap` fix it?
- Why a time-based split instead of a random one? Random splits leak future patterns into training.
- Class imbalance: `scale_pos_weight`, PR-AUC instead of accuracy, threshold tuning.
- `is_attributed` is a proxy label. What does that mean for your claims?
- Why do behaviour features transfer better than raw IDs? Compare the AUC with and without `--use-ids`.
- How does Isolation Forest work? Why is it weak here? (It scores "unusual", not "fraud"; busy real users are unusual too.)
- How would you choose the fusion weights properly? Stacking or logistic regression on labelled outcomes.
- What is SHAP, and how do you get it from LightGBM? (`pred_contrib=True`)
- Concept drift: fraudsters adapt. Monitoring, retraining, graph features that are harder to fake.

## Systems
- Why key Kafka by IP? Per-IP ordering, and a single owner for that IP's state.
- At-least-once vs exactly-once. How does `event_id` + `SET NX` give exactly-once *effects*?
- Why one Lua script? One round trip and atomicity. How would it change on Redis Cluster? Hash tags `{ip}`.
- What is a watermark? What happens to an event that arrives 5 minutes late?
- Sliding vs tumbling windows: overlap, and smoother, faster detection.
- What is training/serving skew, and how did you test for it? (`tests/test_features.py`)
- Where are the bottlenecks? Python scorer CPU, one Redis round trip per event. Fixes: pipelining, more partitions and scorers.
- What happens if Redis, Kafka or Spark goes down? (See ARCHITECTURE.md §4.)
- Go: goroutine per request, atomic pointer swap for lock-free reads, graceful shutdown.

## Databases
- Upsert with `ON CONFLICT`, and why it makes replays safe.
- Partial index on high-risk rows. Composite primary key choice.
- `DISTINCT ON` to get the latest window per IP (see the Grafana panel query).
- Read-only role + statement timeout for LLM SQL.

## GenAI
- How does tool calling work? What stops the agent looping forever? (`MAX_STEPS`)
- Where can LLM-generated code or answers fail, and how did you guard against it? (sqlglot guard, verifier, structured JSON)
- Why keep the LLM out of the real-time path? Latency, cost, non-determinism.
- Which parts did you build with AI coding tools, and what did you have to fix? Prepare 2–3 honest examples, e.g. the pandas 3 timestamp-resolution bug that the bot-timing sanity test caught (every gap came out as 0).

## Honest weaknesses to raise yourself
Simulated data is optimistic. Stealth bots are only 26% caught. Fusion weights are hand-tuned. The graph doesn't work on TalkingData because it has no user agent.
