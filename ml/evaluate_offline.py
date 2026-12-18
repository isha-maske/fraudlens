"""Offline end-to-end evaluation: runs the WHOLE detection logic in batch on a
simulated test file (which has ground truth) and compares each detector with the fusion.

This answers the interview question "how do you know it works?" with numbers.

  python -m ml.evaluate_offline --data data/raw/sim_test.csv
"""
import argparse
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from fraudlens_core import config, risk
from fraudlens_core.features.click_features import build_click_features
from fraudlens_core.features.window_features import (ANOMALY_FEATURES, build_window_features,
                                                      edges_from_clicks, ip_truth)
from fraudlens_core.graph.analysis import analyse
from ml.data import RAW, load_clicks


def report(name, y, score, threshold, clicks_per_ip, fraud_clicks_per_ip):
    pred = (score >= threshold).astype(int)
    caught = (fraud_clicks_per_ip * pred).sum() / max(fraud_clicks_per_ip.sum(), 1)
    return {
        "detector": name,
        "roc_auc": round(roc_auc_score(y, score), 4),
        "pr_auc": round(average_precision_score(y, score), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "fraud_clicks_caught": round(float(caught), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(RAW / "sim_test.csv"))
    a = ap.parse_args()

    meta = json.loads((config.MODELS_DIR / "click_model_meta.json").read_text())
    clf = lgb.Booster(model_file=str(config.MODELS_DIR / "click_model.txt"))
    iso = joblib.load(config.MODELS_DIR / config.IFOREST_FILE)

    clicks = build_click_features(load_clicks(a.data))
    if "is_fraud" not in clicks:
        raise SystemExit("evaluation needs simulated data with is_fraud ground truth")

    # 1) supervised click model -> mean ML risk per IP
    p = clf.predict(clicks[meta["features"]])
    clicks["ml_risk"] = [risk.ml_risk_from_genuine_prob(v, meta["p_ref"]) for v in p]
    ml_ip = clicks.groupby("ip")["ml_risk"].mean()

    # 2) Isolation Forest on windows -> max anomaly per IP
    win = build_window_features(clicks)
    win = win[win["events"] >= iso["min_events"]].copy()
    raw = -iso["model"].score_samples(win[ANOMALY_FEATURES].to_numpy())
    win["anomaly"] = [risk.normalise_anomaly(r, iso["lo"], iso["hi"]) for r in raw]
    an_ip = win.groupby("ip")["anomaly"].max()

    ips = ml_ip.index
    an_ip = an_ip.reindex(ips).fillna(0.0)

    # 3) graph: seeds come from the other two detectors (never from ground truth)
    pre = 0.6 * ml_ip + 0.4 * an_ip
    seeds = pre[pre >= config.HIGH_RISK].index.tolist()
    g_scores, clusters = analyse(edges_from_clicks(clicks), seed_ips=seeds)
    g_ip = pd.Series(g_scores).reindex(ips).fillna(0.0)

    fused = pd.Series([risk.combine(m, an, g) for m, an, g in zip(ml_ip, an_ip, g_ip)], index=ips)

    truth = ip_truth(clicks).reindex(ips)
    clicks_per_ip = clicks.groupby("ip").size().reindex(ips)
    fraud_clicks = clicks.groupby("ip")["is_fraud"].sum().reindex(ips)

    rows = [
        report("ML click model (LightGBM)", truth, ml_ip.to_numpy(), 0.5, clicks_per_ip, fraud_clicks),
        report("Isolation Forest", truth, an_ip.to_numpy(), 0.5, clicks_per_ip, fraud_clicks),
        report("Graph (Union-Find + PPR)", truth, g_ip.to_numpy(), 0.5, clicks_per_ip, fraud_clicks),
        report("FUSED risk engine", truth, fused.to_numpy(), config.MEDIUM_RISK, clicks_per_ip, fraud_clicks),
    ]
    table = pd.DataFrame(rows).set_index("detector")
    print(f"\nIPs evaluated: {len(ips):,} ({int(truth.sum()):,} fraudulent)")
    print(table.to_string())

    # per fraud type: share of each type's clicks on IPs flagged by the fused engine
    flagged = fused[fused >= config.MEDIUM_RISK].index
    by_type = clicks.assign(flag=clicks["ip"].isin(flagged)).groupby("fraud_type")["flag"].mean().round(4)
    print("\nshare of clicks flagged, by traffic type (fused):")
    print(by_type.to_string())
    flagged_clusters = [c for c in clusters if c["flag"]]
    print(f"\nflagged clusters: {len(flagged_clusters)} "
          f"({', '.join(sorted({c['flag'] for c in flagged_clusters}))})")

    out = {"detectors": rows, "flagged_share_by_type": by_type.to_dict(),
           "flagged_clusters": len(flagged_clusters)}
    (config.MODELS_DIR / "eval_report.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
