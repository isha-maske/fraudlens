"""IP-window behaviour features - used by Isolation Forest.

OFFLINE (pandas, this file) uses 5-minute tumbling windows for training.
ONLINE (streaming/spark_stream.py) computes the same columns over 5-minute windows
sliding every minute. Keep the two definitions in sync.
"""
import pandas as pd

ANOMALY_FEATURES = [
    "events", "uniq_devices", "uniq_apps", "uniq_channels", "uniq_uas",
    "fast_repeat_frac", "mean_gap_cv", "devices_per_event",
]
WINDOW_SECONDS = 300
FAST_REPEAT_SECONDS = 2


def device_key(df: pd.DataFrame) -> pd.Series:
    ua = df["user_agent"].astype(str) if "user_agent" in df else "na"
    return df["device"].astype(str) + "|" + df["os"].astype(str) + "|" + ua


def build_window_features(feat_df: pd.DataFrame) -> pd.DataFrame:
    """feat_df must already contain ts, prev_gap, gap_cv (from build_click_features)."""
    d = feat_df.copy()
    d["window_start"] = (d["ts"] // WINDOW_SECONDS) * WINDOW_SECONDS
    d["device_key"] = device_key(d)
    if "user_agent" not in d:
        d["user_agent"] = "na"
    d["fast"] = ((d["prev_gap"] >= 0) & (d["prev_gap"] <= FAST_REPEAT_SECONDS)).astype("int8")
    d["cv_valid"] = d["gap_cv"].where(d["gap_cv"] >= 0)
    agg = d.groupby(["ip", "window_start"], sort=False).agg(
        events=("ts", "size"),
        uniq_devices=("device_key", "nunique"),
        uniq_apps=("app", "nunique"),
        uniq_channels=("channel", "nunique"),
        uniq_uas=("user_agent", "nunique"),
        fast_repeat_frac=("fast", "mean"),
        mean_gap_cv=("cv_valid", "mean"),
    ).reset_index()
    agg["mean_gap_cv"] = agg["mean_gap_cv"].fillna(-1.0)
    agg["devices_per_event"] = agg["uniq_devices"] / agg["events"]
    return agg


def edges_from_clicks(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Bipartite IP <-> device edges with click counts (input to the graph job)."""
    d = feat_df.assign(device_key=device_key(feat_df))
    return d.groupby(["ip", "device_key"]).size().rename("n").reset_index()


def ip_truth(df: pd.DataFrame) -> pd.Series:
    """Ground truth per IP for simulated data: IP is fraud if most of its clicks are."""
    return df.groupby("ip")["is_fraud"].mean().gt(0.5).astype(int)

