"""Spark Structured Streaming job (analytics layer).

Kafka "scored-clicks" ->
  Query 1: 5-min windows sliding every 1 min, per IP -> behaviour features
           -> Isolation Forest anomaly -> risk engine (ML + anomaly + graph)
           -> PostgreSQL ip_risk / alerts, Redis blocklist
  Query 2: 5-min tumbling windows of IP <-> device edges -> PostgreSQL edges (for the graph job)

Watermark of 2 minutes: Spark waits up to 2 minutes for late events, then finalises a
window and drops its state (otherwise state would grow forever).

Run in Docker (recommended - brings its own Java 17 + Python 3.10):
  docker compose -f infra/docker-compose.yml --profile spark up -d --build spark
Run locally instead (needs Java 17 and Python <= 3.11; on Windows also Hadoop winutils):
  spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3 streaming/spark_stream.py

Test the transformations without Kafka/Postgres:
  python -m streaming.spark_stream --selftest data/raw/sim_test.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyspark.sql import DataFrame, SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from pyspark.sql.types import (DoubleType, IntegerType, LongType, StringType,  # noqa: E402
                               StructField, StructType)

from fraudlens_core import config  # noqa: E402

SCHEMA = StructType([
    StructField("ip", LongType()), StructField("app", IntegerType()),
    StructField("device", IntegerType()), StructField("os", IntegerType()),
    StructField("channel", IntegerType()), StructField("click_time", StringType()),
    StructField("user_agent", StringType()), StructField("event_id", StringType()),
    StructField("prev_gap", DoubleType()), StructField("gap_cv", DoubleType()),
    StructField("p_genuine", DoubleType()), StructField("ml_risk", DoubleType()),
])
CHECKPOINT = os.getenv("CHECKPOINT_DIR", "/tmp/fraudlens/checkpoints")


def prepare(events: DataFrame) -> DataFrame:
    return (events
            .withColumn("event_time", F.to_timestamp("click_time"))
            .withColumn("user_agent", F.coalesce("user_agent", F.lit("na")))
            .withColumn("device_key", F.concat_ws("|", "device", "os", "user_agent")))


def window_features(ev: DataFrame, size="5 minutes", slide="1 minute") -> DataFrame:
    """Same definitions as fraudlens_core/features/window_features.py."""
    return (ev.groupBy(F.window("event_time", size, slide).alias("w"), "ip")
            .agg(F.count("*").alias("events"),
                 F.approx_count_distinct("device_key").alias("uniq_devices"),   # HyperLogLog++
                 F.approx_count_distinct("app").alias("uniq_apps"),
                 F.approx_count_distinct("channel").alias("uniq_channels"),
                 F.approx_count_distinct("user_agent").alias("uniq_uas"),
                 F.avg(F.when((F.col("prev_gap") >= 0) & (F.col("prev_gap") <= 2), 1.0)
                        .otherwise(0.0)).alias("fast_repeat_frac"),
                 F.avg(F.when(F.col("gap_cv") >= 0, F.col("gap_cv"))).alias("mean_gap_cv"),
                 F.avg("ml_risk").alias("ml_risk"))
            .withColumn("mean_gap_cv", F.coalesce("mean_gap_cv", F.lit(-1.0)))
            .withColumn("devices_per_event", F.col("uniq_devices") / F.col("events"))
            .select(F.col("w.start").alias("window_start"), F.col("w.end").alias("window_end"), "*")
            .drop("w"))


def edge_counts(ev: DataFrame) -> DataFrame:
    return (ev.groupBy(F.window("event_time", "5 minutes").alias("w"), "ip", "device_key")
            .count()
            .select("ip", "device_key", F.col("w.start").alias("window_start"), F.col("count").alias("n")))


# ---------------------------------------------------------------- sinks (driver side)
class RiskSink:
    """foreachBatch handler: score windows, write Postgres, update blocklist."""

    def __init__(self):
        import joblib
        import psycopg2
        import redis

        self.iso = joblib.load(config.MODELS_DIR / config.IFOREST_FILE)
        self.pg = psycopg2.connect(config.PG_DSN)
        self.pg.autocommit = True
        self.redis = redis.Redis.from_url(config.REDIS_URL)

    def graph_scores(self) -> dict:
        with self.pg.cursor() as cur:
            cur.execute("SELECT ip, score FROM ip_graph_score")
            return dict(cur.fetchall())

    def __call__(self, batch_df: DataFrame, batch_id: int):
        pdf = batch_df.toPandas()
        if pdf.empty:
            return
        scored = score_windows(pdf, self.iso, self.graph_scores())
        rows = [tuple(r) for r in scored[[
            "ip", "window_start", "window_end", "events", "uniq_devices", "uniq_apps",
            "uniq_channels", "uniq_uas", "fast_repeat_frac", "mean_gap_cv", "ml_risk",
            "anomaly", "graph", "risk", "level"]].itertuples(index=False)]
        from psycopg2.extras import execute_values
        with self.pg.cursor() as cur:
            execute_values(cur, """
                INSERT INTO ip_risk (ip, window_start, window_end, events, uniq_devices, uniq_apps,
                    uniq_channels, uniq_uas, fast_repeat_frac, mean_gap_cv, ml_risk, anomaly,
                    graph_score, risk, level)
                VALUES %s
                ON CONFLICT (ip, window_start) DO UPDATE SET
                    window_end=EXCLUDED.window_end, events=EXCLUDED.events,
                    uniq_devices=EXCLUDED.uniq_devices, uniq_apps=EXCLUDED.uniq_apps,
                    uniq_channels=EXCLUDED.uniq_channels, uniq_uas=EXCLUDED.uniq_uas,
                    fast_repeat_frac=EXCLUDED.fast_repeat_frac, mean_gap_cv=EXCLUDED.mean_gap_cv,
                    ml_risk=EXCLUDED.ml_risk, anomaly=EXCLUDED.anomaly,
                    graph_score=EXCLUDED.graph_score, risk=EXCLUDED.risk, level=EXCLUDED.level,
                    updated_at=now()""", rows)
            block = scored[(scored["level"] == "high") & (scored["events"] >= config.MIN_EVENTS_TO_BLOCK)]
            if not block.empty:
                execute_values(cur, """
                    INSERT INTO alerts (ip, window_start, risk, reason) VALUES %s
                    ON CONFLICT (ip, window_start) DO NOTHING""",
                    [(int(r.ip), r.window_start, float(r.risk), r.reason) for r in block.itertuples()])
                self.redis.sadd(config.BLOCKLIST_KEY, *[str(int(i)) for i in block["ip"].unique()])


class EdgeSink:
    def __init__(self):
        import psycopg2
        self.pg = psycopg2.connect(config.PG_DSN)
        self.pg.autocommit = True

    def __call__(self, batch_df: DataFrame, batch_id: int):
        pdf = batch_df.toPandas()
        if pdf.empty:
            return
        from psycopg2.extras import execute_values
        with self.pg.cursor() as cur:
            execute_values(cur, """
                INSERT INTO edges (ip, device_key, window_start, n) VALUES %s
                ON CONFLICT (ip, device_key, window_start) DO UPDATE SET n = EXCLUDED.n""",
                [(int(r.ip), r.device_key, r.window_start, int(r.n)) for r in pdf.itertuples()])


def score_windows(pdf, iso: dict, graph: dict):
    """Pure pandas: anomaly + fusion. Shared by the stream and the self-test."""
    from fraudlens_core import risk

    pdf = pdf.copy()
    enough = pdf["events"] >= iso["min_events"]
    pdf["anomaly"] = 0.0
    if enough.any():
        raw = -iso["model"].score_samples(pdf.loc[enough, iso["features"]].to_numpy())
        pdf.loc[enough, "anomaly"] = [risk.normalise_anomaly(r, iso["lo"], iso["hi"]) for r in raw]
    pdf["graph"] = pdf["ip"].map(lambda i: graph.get(int(i), 0.0))
    pdf["risk"] = [risk.combine(m, a, g) for m, a, g in zip(pdf["ml_risk"], pdf["anomaly"], pdf["graph"])]
    pdf["level"] = pdf["risk"].map(risk.level)

    def reason(r):
        parts = []
        if r.ml_risk >= 0.7:
            parts.append(f"ml_risk={r.ml_risk:.2f}")
        if r.anomaly >= 0.7:
            parts.append(f"anomaly={r.anomaly:.2f}")
        if r.graph >= 0.5:
            parts.append(f"graph={r.graph:.2f}")
        if 0 <= r.mean_gap_cv < 0.2:
            parts.append(f"regular_timing(cv={r.mean_gap_cv:.2f})")
        return ", ".join(parts) or "combined signals"

    pdf["reason"] = [reason(r) for r in pdf.itertuples()]
    return pdf


def run_stream():
    spark = (SparkSession.builder.appName("fraudlens-stream")
             .config("spark.sql.shuffle.partitions", "6")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", config.KAFKA_BOOTSTRAP)
           .option("subscribe", config.TOPIC_SCORED)
           .option("startingOffsets", "latest").load())
    ev = prepare(raw.select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("e")).select("e.*"))
    ev = ev.withWatermark("event_time", "2 minutes")

    q1 = (window_features(ev).writeStream.outputMode("update")
          .foreachBatch(RiskSink()).option("checkpointLocation", f"{CHECKPOINT}/risk")
          .trigger(processingTime="15 seconds").start())
    q2 = (edge_counts(ev).writeStream.outputMode("update")
          .foreachBatch(EdgeSink()).option("checkpointLocation", f"{CHECKPOINT}/edges")
          .trigger(processingTime="30 seconds").start())
    print("streaming queries started:", q1.id, q2.id)
    spark.streams.awaitAnyTermination()


def selftest(path: str):
    """Batch run of the same transformations on a CSV, no Kafka/Postgres needed."""
    import joblib
    import lightgbm as lgb
    import json
    import pandas as pd
    from fraudlens_core.features.click_features import build_click_features
    from fraudlens_core.risk import ml_risk_from_genuine_prob

    meta = json.loads((config.MODELS_DIR / "click_model_meta.json").read_text())
    clf = lgb.Booster(model_file=str(config.MODELS_DIR / "click_model.txt"))
    clicks = build_click_features(pd.read_csv(path))
    clicks["p_genuine"] = clf.predict(clicks[meta["features"]])
    clicks["ml_risk"] = [ml_risk_from_genuine_prob(p, meta["p_ref"]) for p in clicks["p_genuine"]]
    clicks["event_id"] = clicks.index.astype(str)
    clicks["click_time"] = clicks["click_time"].astype(str)
    cols = [f.name for f in SCHEMA.fields]
    spark = SparkSession.builder.master("local[2]").appName("fraudlens-selftest") \
        .config("spark.sql.shuffle.partitions", "4").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    sdf = spark.createDataFrame(clicks[cols], schema=SCHEMA)
    ev = prepare(sdf)
    win = window_features(ev).toPandas()
    edges = edge_counts(ev).toPandas()
    scored = score_windows(win, joblib.load(config.MODELS_DIR / config.IFOREST_FILE), graph={})
    truth = clicks.groupby("ip")["is_fraud"].mean().gt(0.5) if "is_fraud" in clicks else None
    print(f"windows: {len(win):,} | edges: {len(edges):,}")
    print(scored["level"].value_counts().to_string())
    if truth is not None:
        top = scored.groupby("ip")["risk"].max()
        flagged = top[top >= config.MEDIUM_RISK].index
        print(f"IPs flagged: {len(flagged)} | precision vs ground truth: "
              f"{truth.reindex(flagged).mean():.3f} | recall: "
              f"{truth.reindex(flagged).sum() / max(truth.sum(), 1):.3f}")
    spark.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", metavar="CSV")
    a = ap.parse_args()
    selftest(a.selftest) if a.selftest else run_stream()
