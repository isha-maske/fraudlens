"""Click-level features - OFFLINE version (pandas), used for training.

Every feature is CAUSAL: it only uses clicks that happened at or before the current
click. That way the exact same numbers can be computed online (see online_store.py).

Why not the famous TalkingData `next_click` feature? It looks at the FUTURE click,
which does not exist yet when you must score a click in real time -> data leakage.
We use `prev_gap` (time since previous click) instead.

Feature groups
- counts in the current hour bucket:   ip_cnt, ip_app_cnt, ip_app_os_cnt, ip_dev_os_cnt
- distinct counts in the hour bucket:  ip_nu_app, ip_nu_channel, ip_nu_device
- timing:                              prev_gap (same ip+app+device+os)
- running gap statistics per ip+app+device+os: gap_n, gap_mean, gap_std, gap_cv
  (gap_cv = std/mean; bots click at regular intervals -> cv close to 0)
- hour of day
"""
import numpy as np
import pandas as pd

BEHAVIOUR_FEATURES = [
    "ip_cnt", "ip_app_cnt", "ip_app_os_cnt", "ip_dev_os_cnt",
    "ip_nu_app", "ip_nu_channel", "ip_nu_device",
    "prev_gap", "gap_n", "gap_mean", "gap_std", "gap_cv", "hour",
]
ID_FEATURES = ["app", "os", "device", "channel"]
PREV_GAP_MAX = 86400  # seconds; older history expires (matches Redis TTL)
BUCKET_SECONDS = 3600


def to_epoch_seconds(click_time: pd.Series) -> np.ndarray:
    # Resolution-independent (pandas 2 uses ns, pandas 3 may infer s/us).
    ts = pd.to_datetime(click_time, utc=True)
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return ((ts - epoch) // pd.Timedelta(seconds=1)).to_numpy(dtype="int64")


def gap_stats(n, s, ss):
    """Shared by offline and online code so both give identical numbers."""
    n = np.asarray(n, dtype="float64")
    s = np.asarray(s, dtype="float64")
    ss = np.asarray(ss, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n > 0, s / n, -1.0)
        var = np.where(n > 0, np.maximum(ss / n - mean**2, 0.0), 0.0)
        std = np.where(n > 0, np.sqrt(var), -1.0)
        cv = np.where((n >= 2) & (mean > 0), std / mean, -1.0)
    return mean, std, cv


def build_click_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df (sorted by time) with feature columns added."""
    out = df.copy()
    out["ts"] = to_epoch_seconds(out["click_time"])
    out = out.sort_values("ts", kind="stable").reset_index(drop=True)
    b = out["ts"] // BUCKET_SECONDS
    out["bucket"] = b

    def cnt(cols):
        return out.groupby(["bucket"] + cols, sort=False).cumcount().to_numpy() + 1

    out["ip_cnt"] = cnt(["ip"])
    out["ip_app_cnt"] = cnt(["ip", "app"])
    out["ip_app_os_cnt"] = cnt(["ip", "app", "os"])
    out["ip_dev_os_cnt"] = cnt(["ip", "device", "os"])

    def nunique_so_far(col):
        first = (~out.duplicated(["bucket", "ip", col])).astype("int32")
        return first.groupby([out["bucket"], out["ip"]], sort=False).cumsum().to_numpy()

    out["ip_nu_app"] = nunique_so_far("app")
    out["ip_nu_channel"] = nunique_so_far("channel")
    out["ip_nu_device"] = nunique_so_far("device")

    prev = out.groupby(["ip", "app", "device", "os"], sort=False)["ts"].diff()
    prev = prev.where(prev <= PREV_GAP_MAX)
    out["prev_gap"] = prev.fillna(-1).clip(lower=-1).astype("float64")

    g = out.groupby(["ip", "app", "device", "os"], sort=False)["ts"].diff()
    keys = [out["ip"], out["app"], out["device"], out["os"]]
    n = g.notna().astype("int64").groupby(keys, sort=False).cumsum()
    s = g.fillna(0).groupby(keys, sort=False).cumsum()
    ss = (g.fillna(0) ** 2).groupby(keys, sort=False).cumsum()
    mean, std, cv = gap_stats(n, s, ss)
    out["gap_n"] = n.to_numpy()
    out["gap_mean"], out["gap_std"], out["gap_cv"] = mean, std, cv

    out["hour"] = (out["ts"] // 3600) % 24
    return out


def downcast_talkingdata(df: pd.DataFrame) -> pd.DataFrame:
    """Save RAM on big TalkingData samples."""
    for c in ["ip", "app", "device", "os", "channel"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], downcast="unsigned")
    if "is_attributed" in df:
        df["is_attributed"] = df["is_attributed"].fillna(0).astype("uint8")
    return df
