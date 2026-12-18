-- FraudLens PostgreSQL schema (runs automatically on first `docker compose up`)

CREATE TABLE IF NOT EXISTS ip_risk (
    ip               BIGINT           NOT NULL,
    window_start     TIMESTAMPTZ      NOT NULL,
    window_end       TIMESTAMPTZ      NOT NULL,
    events           INT,
    uniq_devices     INT,
    uniq_apps        INT,
    uniq_channels    INT,
    uniq_uas         INT,
    fast_repeat_frac DOUBLE PRECISION,
    mean_gap_cv      DOUBLE PRECISION,
    ml_risk          DOUBLE PRECISION,
    anomaly          DOUBLE PRECISION,
    graph_score      DOUBLE PRECISION,
    risk             DOUBLE PRECISION,
    level            TEXT,
    created_at       TIMESTAMPTZ DEFAULT now(),
    updated_at       TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (ip, window_start)             -- upsert target for streaming updates
);
CREATE INDEX IF NOT EXISTS ip_risk_window_idx  ON ip_risk (window_start DESC);
CREATE INDEX IF NOT EXISTS ip_risk_updated_idx ON ip_risk (updated_at DESC);
CREATE INDEX IF NOT EXISTS ip_risk_high_idx    ON ip_risk (risk DESC) WHERE level = 'high';  -- partial index

CREATE TABLE IF NOT EXISTS edges (
    ip           BIGINT      NOT NULL,
    device_key   TEXT        NOT NULL,
    window_start TIMESTAMPTZ NOT NULL,
    n            INT         NOT NULL,
    PRIMARY KEY (ip, device_key, window_start)
);
CREATE INDEX IF NOT EXISTS edges_window_idx ON edges (window_start DESC);

CREATE TABLE IF NOT EXISTS ip_graph_score (
    ip         BIGINT PRIMARY KEY,
    score      DOUBLE PRECISION NOT NULL,
    updated_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS clusters (
    cluster_id         BIGSERIAL PRIMARY KEY,
    run_at             TIMESTAMPTZ DEFAULT now(),
    cluster_key        TEXT,
    n_ips              INT,
    n_devices          INT,
    n_clicks           BIGINT,
    devices_per_ip     DOUBLE PRECISION,
    max_ips_per_device INT,
    flag               TEXT                     -- 'farm', 'ip_rotation' or NULL
);
CREATE INDEX IF NOT EXISTS clusters_flag_idx ON clusters (run_at DESC) WHERE flag IS NOT NULL;

CREATE TABLE IF NOT EXISTS cluster_members (
    cluster_id BIGINT REFERENCES clusters (cluster_id) ON DELETE CASCADE,
    ip         BIGINT,
    PRIMARY KEY (cluster_id, ip)
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id     BIGSERIAL PRIMARY KEY,
    ip           BIGINT,
    window_start TIMESTAMPTZ,
    risk         DOUBLE PRECISION,
    reason       TEXT,
    created_at   TIMESTAMPTZ DEFAULT now(),
    UNIQUE (ip, window_start)                   -- idempotent inserts
);

CREATE TABLE IF NOT EXISTS reports (
    report_id  BIGSERIAL PRIMARY KEY,
    cluster_id BIGINT,
    report     JSONB,
    status     TEXT,                            -- 'verified' | 'needs_review'
    created_at TIMESTAMPTZ DEFAULT now()
);

-- Read-only role for the LLM agent's SQL tool (defence in depth on top of sql_guard.py)
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'fraud_reader') THEN
        CREATE ROLE fraud_reader LOGIN PASSWORD 'reader';
    END IF;
END
$$;
GRANT CONNECT ON DATABASE fraudlens TO fraud_reader;
GRANT USAGE ON SCHEMA public TO fraud_reader;
GRANT SELECT ON ip_risk, edges, ip_graph_score, clusters, cluster_members, alerts TO fraud_reader;
ALTER ROLE fraud_reader SET statement_timeout = '3s';
