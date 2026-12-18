"""Train the Isolation Forest on IP-window behaviour features (no labels needed).

How it works: build many random trees that split features at random values.
Unusual points get isolated in FEWER splits -> short average path -> anomalous.

Default data: simulated traffic, because the live stream comes from the simulator and
TalkingData has no user_agent column (uniq_uas would always be 1).

Usage
  python -m ml.train_iforest --data data/raw/sim_train.csv
"""
import argparse
import json

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from fraudlens_core import config
from fraudlens_core.features.click_features import build_click_features
from fraudlens_core.features.window_features import ANOMALY_FEATURES, build_window_features
from ml.data import RAW, load_clicks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(RAW / "sim_train.csv"))
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--out", default=config.IFOREST_FILE, help="file name inside models/")
    ap.add_argument("--min-events", type=int, default=3,
                    help="ignore windows with very few clicks (too little evidence)")
    a = ap.parse_args()

    clicks = build_click_features(load_clicks(a.data, a.nrows))
    win = build_window_features(clicks)
    win = win[win["events"] >= a.min_events]
    X = win[ANOMALY_FEATURES].to_numpy()

    model = IsolationForest(n_estimators=300, max_samples=4096, contamination="auto", random_state=42)
    model.fit(X)
    raw = -model.score_samples(X)                 # higher = more anomalous
    lo, hi = float(np.percentile(raw, 50)), float(np.percentile(raw, 99))

    metrics = {"windows": int(len(win))}
    if "is_fraud" in clicks:
        truth = clicks.assign(window_start=(clicks["ts"] // 300) * 300) \
                      .groupby(["ip", "window_start"])["is_fraud"].mean().gt(0.5).astype(int)
        y = win.set_index(["ip", "window_start"]).index.map(truth).to_numpy()
        metrics["window_roc_auc"] = float(roc_auc_score(y, raw))
        metrics["window_pr_auc"] = float(average_precision_score(y, raw))

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": ANOMALY_FEATURES, "lo": lo, "hi": hi,
                 "min_events": a.min_events}, config.MODELS_DIR / a.out)
    (config.MODELS_DIR / "iforest_meta.json").write_text(json.dumps({"lo": lo, "hi": hi, **metrics}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
