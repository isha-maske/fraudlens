"""Graph job: every 2 minutes, build the IP <-> device graph from the last 30 minutes,
find clusters (Union-Find), spread suspicion (Personalized PageRank), and write
ip_graph_score + clusters to PostgreSQL. The Spark job reads ip_graph_score on its
next micro-batch, so graph evidence feeds back into the risk score.

  python -m graph_job.graph_job            # loop forever
  python -m graph_job.graph_job --once     # single run
"""
import argparse
import logging
import time

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

from fraudlens_core import config
from fraudlens_core.graph.analysis import analyse

log = logging.getLogger("graph_job")
LOOKBACK = "30 minutes"


RETENTION = """
    DELETE FROM edges    WHERE window_start < now() - interval '3 hours';
    DELETE FROM ip_risk  WHERE window_start < now() - interval '3 hours';
    DELETE FROM clusters WHERE run_at       < now() - interval '3 hours';
    DELETE FROM alerts   WHERE created_at   < now() - interval '1 day';
"""


def cleanup(pg):
    """Keep the database small when the system runs 24/7 (cluster members cascade)."""
    with pg.cursor() as cur:
        cur.execute(RETENTION)
    pg.commit()


def run_once(pg):
    with pg.cursor() as cur:
        cur.execute(f"""
            SELECT ip, device_key, SUM(n) AS n FROM edges
            WHERE window_start >= now() - interval '{LOOKBACK}'
            GROUP BY ip, device_key""")
        edges = pd.DataFrame(cur.fetchall(), columns=["ip", "device_key", "n"])
        cur.execute(f"""
            SELECT DISTINCT ip FROM ip_risk
            WHERE window_start >= now() - interval '{LOOKBACK}'
              AND (0.6 * ml_risk + 0.4 * anomaly) >= %s""", (config.HIGH_RISK,))
        seeds = [r[0] for r in cur.fetchall()]
    if edges.empty:
        log.info("no edges yet")
        return
    scores, clusters = analyse(edges, seed_ips=seeds)
    keep = [c for c in clusters if c["flag"]] + \
           sorted([c for c in clusters if not c["flag"]], key=lambda c: -c["n_clicks"])[:20]
    with pg.cursor() as cur:
        execute_values(cur, """
            INSERT INTO ip_graph_score (ip, score) VALUES %s
            ON CONFLICT (ip) DO UPDATE SET score = EXCLUDED.score, updated_at = now()""",
            [(int(ip), float(s)) for ip, s in scores.items()])
        for c in keep:
            cur.execute("""
                INSERT INTO clusters (cluster_key, n_ips, n_devices, n_clicks, devices_per_ip,
                                      max_ips_per_device, flag)
                VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING cluster_id""",
                (c["cluster_key"], c["n_ips"], c["n_devices"], c["n_clicks"], c["devices_per_ip"],
                 c["max_ips_per_device"], c["flag"]))
            cid = cur.fetchone()[0]
            execute_values(cur, "INSERT INTO cluster_members (cluster_id, ip) VALUES %s",
                           [(cid, int(ip)) for ip in c["ips"]])
    pg.commit()
    log.info("edges=%d seeds=%d clusters_saved=%d flagged=%d", len(edges), len(seeds), len(keep),
             sum(1 for c in keep if c["flag"]))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=int, default=120)
    a = ap.parse_args()
    pg = psycopg2.connect(config.PG_DSN)
    while True:
        try:
            run_once(pg)
            cleanup(pg)
        except Exception:
            log.exception("graph run failed")
            pg.rollback()
        if a.once:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
