"""Real-time scorer (speed layer).

Kafka "clicks" -> Redis features -> LightGBM -> Kafka "scored-clicks"

- Micro-batching: poll up to 500 events (or 200 ms), predict them in one LightGBM call.
- Delivery: at-least-once. We commit Kafka offsets only AFTER the scored events are sent;
  duplicates after a crash are skipped by the event_id check in the Redis Lua script.
- Heavy hitters: Count-Min Sketch + min-heap keeps the top-20 busiest IPs (pushed to Redis).
- Metrics on :8001/metrics for Prometheus.

  python -m services.scorer
"""
import json
import logging
import time

import lightgbm as lgb
import numpy as np
import redis
from kafka import KafkaConsumer, KafkaProducer
from prometheus_client import Counter, Histogram, start_http_server

from fraudlens_core import config
from fraudlens_core.features.click_features import to_epoch_seconds
from fraudlens_core.features.online_store import OnlineFeatureStore
from fraudlens_core.risk import ml_risk_from_genuine_prob
from fraudlens_core.sketches.count_min import HeavyHitters

log = logging.getLogger("scorer")
EVENTS = Counter("fraudlens_scored_events_total", "events scored")
DUPLICATES = Counter("fraudlens_duplicate_events_total", "duplicate events skipped")
BATCH_SECONDS = Histogram("fraudlens_score_batch_seconds", "time to score one micro-batch")
E2E_MS = Histogram("fraudlens_end_to_end_ms", "ingest -> scored latency (ms)",
                   buckets=(5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000))

KEEP = ["ip", "app", "device", "os", "channel", "click_time", "user_agent", "event_id"]


class Scorer:
    def __init__(self, redis_client):
        meta = json.loads((config.MODELS_DIR / "click_model_meta.json").read_text())
        self.features = meta["features"]
        self.p_ref = meta["p_ref"]
        self.model = lgb.Booster(model_file=str(config.MODELS_DIR / "click_model.txt"))
        self.store = OnlineFeatureStore(redis_client)
        self.redis = redis_client
        self.hh = HeavyHitters(k=20)
        self._last_hh_push = 0.0

    def score(self, events: list[dict]) -> list[dict]:
        rows, kept = [], []
        ts_all = to_epoch_seconds([e["click_time"] for e in events])
        for e, ts in zip(events, ts_all):
            f = self.store.update_and_get(e["ip"], e["app"], e["device"], e["os"], e["channel"],
                                          int(ts), e.get("event_id", ""))
            if f is None:
                DUPLICATES.inc()
                continue
            f.update({k: e[k] for k in ("app", "os", "device", "channel")})
            rows.append(f)
            kept.append(e)
            self.hh.add(e["ip"])
        if not rows:
            return []
        X = np.array([[r[c] for c in self.features] for r in rows], dtype="float64")
        p = self.model.predict(X)
        out = []
        for e, r, pg in zip(kept, rows, p):
            rec = {k: e.get(k) for k in KEEP}
            rec.update({"prev_gap": r["prev_gap"], "gap_cv": r["gap_cv"], "ip_cnt": r["ip_cnt"],
                        "p_genuine": float(pg), "ml_risk": ml_risk_from_genuine_prob(pg, self.p_ref)})
            if e.get("ingest_ts"):
                E2E_MS.observe(time.time() * 1000 - e["ingest_ts"])
            out.append(rec)
        self.push_heavy_hitters()
        return out

    def push_heavy_hitters(self, every=10.0):
        if time.time() - self._last_hh_push < every:
            return
        top = self.hh.top()
        if top:
            pipe = self.redis.pipeline()
            pipe.delete(config.HEAVY_HITTERS_KEY)
            pipe.zadd(config.HEAVY_HITTERS_KEY, {ip: c for ip, c in top})
            pipe.execute()
        self._last_hh_push = time.time()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    start_http_server(8001)
    scorer = Scorer(redis.Redis.from_url(config.REDIS_URL))
    consumer = KafkaConsumer(
        config.TOPIC_CLICKS, bootstrap_servers=config.KAFKA_BOOTSTRAP,
        group_id="fraudlens-scorer", enable_auto_commit=False, auto_offset_reset="latest",
        max_poll_records=500, value_deserializer=lambda b: json.loads(b))
    producer = KafkaProducer(
        bootstrap_servers=config.KAFKA_BOOTSTRAP, linger_ms=5, acks=1,
        key_serializer=lambda k: str(k).encode(), value_serializer=lambda v: json.dumps(v).encode())
    log.info("scorer running: %s -> %s", config.TOPIC_CLICKS, config.TOPIC_SCORED)
    while True:
        batch = consumer.poll(timeout_ms=200)
        events = [m.value for msgs in batch.values() for m in msgs]
        if not events:
            continue
        with BATCH_SECONDS.time():
            scored = scorer.score(events)
        for rec in scored:
            producer.send(config.TOPIC_SCORED, key=rec["ip"], value=rec)   # keyed by IP
        producer.flush()
        consumer.commit()                        # commit only after output is safely sent
        EVENTS.inc(len(scored))


if __name__ == "__main__":
    main()
