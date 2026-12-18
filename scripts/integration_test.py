"""Integration test against REAL Redis + PostgreSQL (Kafka is bypassed).

Runs: simulated events -> Scorer (Redis Lua features + LightGBM) -> Spark windowing
-> RiskSink/EdgeSink (Postgres upserts, Redis blocklist) -> graph job -> sinks again
(graph score feeds back) -> LLM agent (mock) with the read-only DB user.

Needs: docker compose infra up (Redis + Postgres) and trained models.
  python scripts/integration_test.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402
import psycopg2  # noqa: E402
import redis  # noqa: E402

from fraudlens_core import config  # noqa: E402


def main(minutes=40):
    r = redis.Redis.from_url(config.REDIS_URL)
    r.flushdb()
    pg = psycopg2.connect(config.PG_DSN)
    pg.autocommit = True
    with pg.cursor() as cur:
        cur.execute("TRUNCATE ip_risk, edges, ip_graph_score, clusters, cluster_members, alerts, reports")

    # 1) simulated events, re-based so they end 'now' (the graph job looks at the last 30 min)
    df = pd.read_csv(config.DATA_DIR / "raw" / "sim_test.csv")
    t = pd.to_datetime(df["click_time"], utc=True)
    df = df[t < t.min() + pd.Timedelta(minutes=minutes)].copy()
    t = pd.to_datetime(df["click_time"], utc=True)
    shift = pd.Timestamp.now(tz="UTC").floor("s") - t.max()
    df["click_time"] = (t + shift).dt.strftime("%Y-%m-%d %H:%M:%S")
    truth = df.groupby("ip")["is_fraud"].mean().gt(0.5)
    events = df.drop(columns=["is_fraud", "fraud_type", "attributed_time", "is_attributed"]).to_dict("records")
    for i, e in enumerate(events):
        e["event_id"] = f"it-{i}"

    # 2) scorer with real Redis
    from services.scorer import Scorer
    scorer = Scorer(r)
    t0 = time.time()
    scored = []
    for i in range(0, len(events), 500):
        scored += scorer.score(events[i:i + 500])
    dt = time.time() - t0
    print(f"scorer: {len(scored):,} events in {dt:.1f}s ({len(scored) / dt:,.0f} events/s, real Redis)")
    dup = scorer.score(events[:100])
    assert dup == [], "duplicates must be skipped"
    print("idempotency: re-sent 100 events -> 0 re-scored  OK")

    # 3) Spark windowing on the scored events + real sinks
    from pyspark.sql import SparkSession
    from streaming.spark_stream import SCHEMA, EdgeSink, RiskSink, edge_counts, prepare, window_features
    spark = SparkSession.builder.master("local[2]").config("spark.sql.shuffle.partitions", "4").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    cols = [f.name for f in SCHEMA.fields]
    sdf = spark.createDataFrame(pd.DataFrame(scored)[cols], schema=SCHEMA)
    ev = prepare(sdf)
    risk_sink, edge_sink = RiskSink(), EdgeSink()
    edge_sink(edge_counts(ev), 0)
    risk_sink(window_features(ev), 0)

    # 4) graph job, then sinks again so graph scores feed the risk
    from graph_job.graph_job import run_once
    run_once(psycopg2.connect(config.PG_DSN))
    risk_sink(window_features(ev), 1)

    with pg.cursor() as cur:
        cur.execute("SELECT count(*), count(*) FILTER (WHERE level='high') FROM ip_risk")
        n, high = cur.fetchone()
        cur.execute("SELECT count(*) FROM clusters WHERE flag IS NOT NULL")
        flagged = cur.fetchone()[0]
        cur.execute("SELECT ip, max(risk) FROM ip_risk GROUP BY ip")
        ip_max = dict(cur.fetchall())
    blocked = {int(x) for x in r.smembers(config.BLOCKLIST_KEY)}
    flagged_ips = [ip for ip, s in ip_max.items() if s >= config.MEDIUM_RISK]
    prec = truth.reindex(flagged_ips).mean()
    rec = truth.reindex(flagged_ips).sum() / truth.sum()
    print(f"postgres: {n:,} ip windows ({high:,} high) | flagged clusters: {flagged} | "
          f"blocklist: {len(blocked)} IPs")
    print(f"IPs flagged (>= medium): {len(flagged_ips)} | precision {prec:.3f} | recall {rec:.3f}")
    print(f"blocklisted IPs that are truly fraudulent: {truth.reindex(list(blocked)).mean():.3f}")

    # 5) agent with mock LLM through the read-only user
    from agent.investigator import MockLLM, investigate
    from agent.tools import Database, Tools
    ro = Database(config.PG_READONLY_DSN)
    with pg.cursor() as cur:
        cur.execute("SELECT cluster_id FROM clusters WHERE flag IS NOT NULL ORDER BY n_clicks DESC LIMIT 1")
        cid = cur.fetchone()[0]
    rep = investigate(cid, Tools(ro), MockLLM())
    print(f"agent: cluster {cid} -> {rep['verdict']} / {rep['fraud_type']} / {rep['verification']['status']}")
    print("  ", rep["summary"])
    bad = investigate(cid, Tools(ro), MockLLM(hallucinate=True))
    print(f"agent (hallucinating): {bad['verification']['status']} -> {bad['verification']['problems'][0]}")
    print("run_sql via guard:", Tools(ro).run_sql("SELECT level, count(*) AS n FROM ip_risk GROUP BY level"))
    try:
        ro.query("DELETE FROM alerts")
        print("read-only user could delete - FAIL")
    except Exception as e:
        print("read-only DB user blocked DELETE  OK:", type(e).__name__)
    spark.stop()


if __name__ == "__main__":
    main()
