"""Dataset loading helpers."""
from pathlib import Path

import pandas as pd

from fraudlens_core import config
from fraudlens_core.features.click_features import downcast_talkingdata

RAW = config.DATA_DIR / "raw"
TALKINGDATA_CANDIDATES = ["train.csv", "train_sample.csv"]
TD_COLS = ["ip", "app", "device", "os", "channel", "click_time", "is_attributed"]


def default_training_file() -> Path:
    """Prefer real TalkingData if you downloaded it; otherwise use simulated data."""
    for name in TALKINGDATA_CANDIDATES:
        if (RAW / name).exists():
            return RAW / name
    sim = RAW / "sim_train.csv"
    if not sim.exists():
        raise SystemExit(
            "No data found. Either download TalkingData into data/raw/ or run:\n"
            "  python -m simulator.generate_traffic --out data/raw/sim_train.csv --hours 3 --seed 1"
        )
    return sim


def load_clicks(path, nrows=None, skiprows=None) -> pd.DataFrame:
    """Read clicks. Slices of big files are cached in data/processed/ as a pickle, so the
    second run skips the slow pass over the first 180M rows of TalkingData."""
    path = Path(path)
    cache = None
    if (nrows or skiprows) and path.stat().st_size > 500_000_000:
        cache = config.DATA_DIR / "processed" / f"{path.stem}_skip{skiprows or 0}_n{nrows or 'all'}.pkl"
        if cache.exists():
            df = pd.read_pickle(cache)
            print(f"loaded {len(df):,} rows from cache {cache.name}")
            return df
    header = pd.read_csv(path, nrows=0).columns.tolist()
    usecols = [c for c in header if c in TD_COLS + ["user_agent", "is_fraud", "fraud_type"]]
    kw = {"usecols": usecols, "nrows": nrows}
    if skiprows:
        kw["skiprows"] = range(1, skiprows + 1)   # keep the header row
    df = pd.read_csv(path, **kw)
    df = downcast_talkingdata(df)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache)
    print(f"loaded {len(df):,} rows from {path.name}"
          + (" (simulated, has ground-truth is_fraud)" if "is_fraud" in df else " (TalkingData)"))
    return df


def time_split(df: pd.DataFrame, valid_frac=0.2):
    """Train on the past, validate on the future - never shuffle time-series rows."""
    cut = df["ts"].quantile(1 - valid_frac)
    return df[df["ts"] < cut], df[df["ts"] >= cut]


def time_split3(df: pd.DataFrame, valid_frac=0.15, test_frac=0.15):
    """past -> train | next -> valid (early stopping, choices) | latest -> test (reported once)."""
    c1 = df["ts"].quantile(1 - valid_frac - test_frac)
    c2 = df["ts"].quantile(1 - test_frac)
    return df[df["ts"] < c1], df[(df["ts"] >= c1) & (df["ts"] < c2)], df[df["ts"] >= c2]
