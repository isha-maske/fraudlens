"""Publisher-level fraud model (optional) - uses BuzzCity's REAL fraud labels.

BuzzCity (FDMA 2012) labels each PUBLISHER as OK / Observation / Fraud, not each click.
So we aggregate clicks into ONE ROW PER PUBLISHER and train on that. Expect only a few
thousand rows - use cross-validation and report mean +- std.

Never copy a publisher's label onto its individual clicks and call them "fraud clicks".

Column names differ between copies of the dataset, so they are arguments. Check your
files with `head` and adjust. Defaults follow the commonly used FDMA 2012 field names.

  python -m ml.train_publisher_model --clicks data/raw/buzzcity/clicks.csv \
      --publishers data/raw/buzzcity/publishers.csv

  python -m ml.train_publisher_model --demo-sim     # test the pipeline on simulated data
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fraudlens_core import config
from ml.data import RAW


def publisher_features(clicks: pd.DataFrame, pub: str, ip: str, ua: str, ts: str,
                       country: str = None, campaign: str = None) -> pd.DataFrame:
    c = clicks.copy()
    c["_t"] = pd.to_datetime(c[ts], utc=True)
    c = c.sort_values([pub, "_t"])
    c["_gap"] = c.groupby(pub)["_t"].diff().dt.total_seconds()
    c["_hour"] = c["_t"].dt.hour
    g = c.groupby(pub)
    f = pd.DataFrame({
        "n_clicks": g.size(),
        "uniq_ips": g[ip].nunique(),
        "uniq_uas": g[ua].nunique(),
        "top_ip_share": g[ip].agg(lambda s: s.value_counts(normalize=True).iloc[0]),
        "gap_median": g["_gap"].median(),
        "gap_cv": g["_gap"].std() / g["_gap"].mean(),
        "fast_gap_frac": g["_gap"].agg(lambda s: (s <= 2).mean()),
        "hour_entropy": g["_hour"].agg(lambda s: -(s.value_counts(normalize=True)
                                                  * np.log2(s.value_counts(normalize=True))).sum()),
    })
    f["clicks_per_ip"] = f["n_clicks"] / f["uniq_ips"]
    if country:
        f["uniq_countries"] = g[country].nunique()
    if campaign:
        f["uniq_campaigns"] = g[campaign].nunique()
    return f.fillna(-1)


def cross_validate(X: pd.DataFrame, y: pd.Series, folds=5):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    aucs, aps = [], []
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15,
              "min_child_samples": 10, "verbose": -1, "seed": 42,
              "scale_pos_weight": float((y == 0).sum() / max((y == 1).sum(), 1))}
    for tr, va in skf.split(X, y):
        m = lgb.train(params, lgb.Dataset(X.iloc[tr], y.iloc[tr]), 300)
        p = m.predict(X.iloc[va])
        aucs.append(roc_auc_score(y.iloc[va], p))
        aps.append(average_precision_score(y.iloc[va], p))
    final = lgb.train(params, lgb.Dataset(X, y), 300)
    return final, {"roc_auc_mean": float(np.mean(aucs)), "roc_auc_std": float(np.std(aucs)),
                   "pr_auc_mean": float(np.mean(aps)), "pr_auc_std": float(np.std(aps)),
                   "publishers": int(len(y)), "fraud_publishers": int(y.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clicks")
    ap.add_argument("--publishers")
    ap.add_argument("--pub-col", default="partnerid")
    ap.add_argument("--label-col", default="status")
    ap.add_argument("--ip-col", default="iplong")
    ap.add_argument("--ua-col", default="agent")
    ap.add_argument("--time-col", default="timeat")
    ap.add_argument("--country-col", default="cntr")
    ap.add_argument("--campaign-col", default="cid")
    ap.add_argument("--observation-as-fraud", action="store_true",
                    help="treat 'Observation' publishers as fraud (default: drop them)")
    ap.add_argument("--demo-sim", action="store_true")
    a = ap.parse_args()

    if a.demo_sim:
        clicks = pd.read_csv(RAW / "sim_train.csv")
        X = publisher_features(clicks, "channel", "ip", "user_agent", "click_time")
        y = pd.Series((X.index >= 470).astype(int), index=X.index)   # simulator's fraud channels
    else:
        if not (a.clicks and a.publishers):
            raise SystemExit("give --clicks and --publishers, or use --demo-sim")
        clicks = pd.read_csv(a.clicks)
        pubs = pd.read_csv(a.publishers)
        X = publisher_features(clicks, a.pub_col, a.ip_col, a.ua_col, a.time_col,
                               a.country_col if a.country_col in clicks else None,
                               a.campaign_col if a.campaign_col in clicks else None)
        lab = pubs.set_index(a.pub_col)[a.label_col].astype(str).str.strip().str.lower()
        if not a.observation_as_fraud:
            lab = lab[lab != "observation"]
        y = lab.isin(["fraud", "observation"]).astype(int)
        X = X.loc[X.index.intersection(y.index)]
        y = y.loc[X.index]

    model, metrics = cross_validate(X, y)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(str(config.MODELS_DIR / "publisher_model.txt"))
    (config.MODELS_DIR / "publisher_model_meta.json").write_text(
        json.dumps({"features": list(X.columns), "metrics": metrics, "demo": a.demo_sim}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
