"""Tools the investigator agent can call. Each returns plain JSON-able data."""
import decimal
import datetime

from agent.sql_guard import validate


def _clean(v):
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.isoformat()
    return v


class Database:
    """Thin wrapper so tools can be tested with a fake database."""

    def __init__(self, dsn: str):
        import psycopg2
        self.conn = psycopg2.connect(dsn)
        self.conn.autocommit = True

    def query(self, sql: str, params=()):
        with self.conn.cursor() as cur:
            cur.execute("SET statement_timeout = 3000")
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return [{c: _clean(v) for c, v in zip(cols, row)} for row in cur.fetchall()]


class Tools:
    def __init__(self, db):
        self.db = db

    def get_cluster_stats(self, cluster_id: int) -> dict:
        rows = self.db.query("SELECT * FROM clusters WHERE cluster_id = %s", (cluster_id,))
        if not rows:
            return {"error": f"cluster {cluster_id} not found"}
        c = rows[0]
        ips = self.db.query("""
            SELECT m.ip, r.risk, r.events, r.mean_gap_cv, r.fast_repeat_frac, r.uniq_devices
            FROM cluster_members m
            LEFT JOIN LATERAL (
                SELECT * FROM ip_risk WHERE ip = m.ip ORDER BY window_start DESC LIMIT 1
            ) r ON TRUE
            WHERE m.cluster_id = %s ORDER BY r.risk DESC NULLS LAST""", (cluster_id,))
        risks = [r["risk"] for r in ips if r.get("risk") is not None]
        return {
            "cluster_id": cluster_id, "flag": c["flag"], "n_ips": c["n_ips"],
            "n_devices": c["n_devices"], "n_clicks": c["n_clicks"],
            "devices_per_ip": c["devices_per_ip"], "max_ips_per_device": c["max_ips_per_device"],
            "avg_risk": round(sum(risks) / len(risks), 4) if risks else None,
            "high_risk_ips": sum(1 for r in risks if r >= 0.7),
            "top_ips": ips[:10],
        }

    def get_ip_history(self, ip: int, limit: int = 12) -> list:
        return self.db.query("""
            SELECT window_start, events, uniq_devices, uniq_apps, fast_repeat_frac, mean_gap_cv,
                   ml_risk, anomaly, graph_score, risk, level
            FROM ip_risk WHERE ip = %s ORDER BY window_start DESC LIMIT %s""", (ip, limit))

    def run_sql(self, query: str) -> list:
        return self.db.query(validate(query))

    def call(self, name: str, args: dict):
        fn = {"get_cluster_stats": self.get_cluster_stats, "get_ip_history": self.get_ip_history,
              "run_sql": self.run_sql}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except Exception as e:          # errors go back to the LLM so it can correct itself
            return {"error": str(e)}


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_cluster_stats",
        "description": "Statistics for a device/IP cluster: sizes, click count, devices per IP, "
                       "max IPs per device, average risk and the riskiest member IPs.",
        "parameters": {"type": "object", "properties": {"cluster_id": {"type": "integer"}},
                       "required": ["cluster_id"]}}},
    {"type": "function", "function": {
        "name": "get_ip_history",
        "description": "Recent 5-minute windows for one IP with behaviour features and risk scores.",
        "parameters": {"type": "object", "properties": {"ip": {"type": "integer"},
                                                         "limit": {"type": "integer"}},
                       "required": ["ip"]}}},
    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Run a read-only PostgreSQL SELECT on tables ip_risk, clusters, "
                       "cluster_members, ip_graph_score, alerts, edges.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
]
