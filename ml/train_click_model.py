"""Train the click-level LightGBM model.

Target: is_attributed (1 = click led to an app install = genuine).
This is a PROXY label - TalkingData has no confirmed-fraud label. The model learns
"how genuine does this click look"; the risk engine turns that into a fraud risk.

Data is split BY TIME into three parts:
  train (oldest 70%)  -> fit the trees
  valid (next 15%)    -> early stopping and every choice you make (features, settings)
  test  (newest 15%)  -> reported once; never used for decisions, so it stays an honest score

Usage
  python -m ml.train_click_model                         # auto-picks TalkingData or sim data
  python -m ml.train_click_model --data data/raw/train.csv --skiprows 179903890 --nrows 5000000
  python -m ml.train_click_model ... --use-ids           # also use raw app/os/device/channel ids
  python -m ml.train_click_model ... --ablate 6          # try dropping each of the 6 most-drifting features
  python -m ml.train_click_model ... --drop hour,gap_n,ip_cnt

Why behaviour-only features by default? Raw IDs (app=19, channel=480) are specific to one
dataset. Behaviour features (counts, timing, gap regularity) transfer to new traffic,
including the live simulator. Compare runs with and without --use-ids.
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraudlens_core import config
from fraudlens_core.features.click_features import BEHAVIOUR_FEATURES, ID_FEATURES, build_click_features
from fraudlens_core.risk import ml_risk_from_genuine_prob
from ml.data import default_training_file, load_clicks, time_split3


def adversarial_check(train, valid, features, n=200_000, quiet=False):
    """Adversarial validation: can a model tell training rows from validation rows?
    AUC ~0.5 = same distribution (good). AUC near 1 = the periods differ, and the top
    features are the ones causing it - those can make the model worse on future data."""
    tr = train[features].sample(min(n, len(train)), random_state=0)
    va = valid[features].sample(min(n, len(valid)), random_state=0)
    X = pd.concat([tr, va])
    y = np.r_[np.zeros(len(tr)), np.ones(len(va))]
    idx = np.random.default_rng(0).permutation(len(X))
    cut = int(len(X) * 0.7)
    m = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 31, "learning_rate": 0.1},
                  lgb.Dataset(X.iloc[idx[:cut]], y[idx[:cut]]), 50)
    auc = roc_auc_score(y[idx[cut:]], m.predict(X.iloc[idx[cut:]]))
    gain = sorted(zip(features, m.feature_importance("gain")), key=lambda kv: -kv[1])
    total = sum(g for _, g in gain) or 1
    if not quiet:
        top = ", ".join(f"{f} ({g / total:.0%})" for f, g in gain[:5])
        print(f"adversarial validation AUC = {auc:.3f} (0.5 = train and valid look alike) | most different: {top}")
    return auc, [f for f, _ in gain]


def fit(train, valid, features, categorical, pos_weight, rounds, verbose=True):
    params = {
        "objective": "binary", "metric": "auc",          # early stopping watches AUC only
        "learning_rate": 0.05, "num_leaves": 31, "max_depth": -1, "min_child_samples": 500,
        "lambda_l2": 1.0,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "scale_pos_weight": pos_weight,                  # handles heavy class imbalance (capped)
        "verbose": -1, "seed": 42,
    }
    cat = [c for c in categorical if c in features]
    dtrain = lgb.Dataset(train[features], train["is_attributed"], categorical_feature=cat or "auto")
    dvalid = lgb.Dataset(valid[features], valid["is_attributed"], reference=dtrain)
    callbacks = [lgb.early_stopping(50, first_metric_only=True, verbose=False)]
    if verbose:
        callbacks.append(lgb.log_evaluation(50))
    return lgb.train(params, dtrain, rounds, valid_sets=[dvalid], callbacks=callbacks)


def score(model, df, features):
    p = model.predict(df[features], num_iteration=model.best_iteration)
    y = df["is_attributed"].to_numpy()
    return p, float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--skiprows", type=int, default=None, help="skip the first N rows (TalkingData is huge)")
    ap.add_argument("--use-ids", action="store_true")
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--drop", default="hour,gap_n",
                    help="comma-separated features to leave out. Defaults: 'hour' (a 5M-row slice spans only "
                         "~3 hours, so validation hours never appear in training) and 'gap_n' (counts all "
                         "history since the slice began). Use --drop '' to keep everything.")
    ap.add_argument("--ablate", type=int, default=0,
                    help="before the final fit, try removing each of the N most-drifting features one at "
                         "a time and print a table (decisions use VALID only)")
    ap.add_argument("--model-name", default="click_model",
                    help="saved as models/<name>.txt. The live scorer and evaluation use 'click_model'; "
                         "save the TalkingData benchmark under another name, e.g. click_model_talkingdata")
    ap.add_argument("--pos-weight", type=float, default=100.0,
                    help="cap on scale_pos_weight; the raw neg/pos ratio (~500 on TalkingData) is extreme")
    a = ap.parse_args()

    path = a.data or default_training_file()
    df = build_click_features(load_clicks(path, a.nrows, a.skiprows))
    dropped = {f.strip() for f in a.drop.split(",") if f.strip()}
    features = [f for f in BEHAVIOUR_FEATURES + (ID_FEATURES if a.use_ids else []) if f not in dropped]
    categorical = ID_FEATURES if a.use_ids else []
    print(f"features ({len(features)}): {features}")
    train, valid, test = time_split3(df)
    pos = int(train["is_attributed"].sum())
    neg = len(train) - pos
    pos_weight = float(min(neg / max(pos, 1), a.pos_weight))
    print(f"train {len(train):,} rows ({pos:,} genuine) | valid {len(valid):,} | test {len(test):,}")
    print(f"scale_pos_weight = {pos_weight:.1f} (raw ratio {neg / max(pos, 1):.1f})")
    _, drift_order = adversarial_check(train, valid, features)

    if a.ablate:
        print("\nablation (drop one feature, judge on VALID):")
        print(f"{'dropped':<16}{'valid_auc':>10}{'valid_pr':>10}{'trees':>7}")
        base = fit(train, valid, features, categorical, pos_weight, a.rounds, verbose=False)
        _, auc, pr = score(base, valid, features)
        print(f"{'(none)':<16}{auc:>10.4f}{pr:>10.4f}{base.best_iteration:>7}")
        for f in [f for f in drift_order if f not in ID_FEATURES][:a.ablate]:
            feats = [x for x in features if x != f]
            m = fit(train, valid, feats, categorical, pos_weight, a.rounds, verbose=False)
            _, auc, pr = score(m, valid, feats)
            print(f"{f:<16}{auc:>10.4f}{pr:>10.4f}{m.best_iteration:>7}")
        print("-> add features that RAISE valid_auc when dropped to --drop, then rerun without --ablate\n")

    model = fit(train, valid, features, categorical, pos_weight, a.rounds)
    p_valid, v_auc, v_pr = score(model, valid, features)
    p_test, t_auc, t_pr = score(model, test, features)
    first = lgb.Booster(model_str=model.model_to_string(num_iteration=1))
    metrics = {
        "label": "is_attributed (proxy)",
        "valid_roc_auc": v_auc, "valid_pr_auc": v_pr,
        "test_roc_auc": t_auc, "test_pr_auc": t_pr,
        "test_auc_with_1_tree": float(roc_auc_score(test["is_attributed"], first.predict(test[features]))),
        "best_iteration": int(model.best_iteration),
        "test_positive_rate": float(test["is_attributed"].mean()),
        "train_rows": int(len(train)), "valid_rows": int(len(valid)), "test_rows": int(len(test)),
    }
    yv = valid["is_attributed"].to_numpy()
    p_ref = float(np.median(p_valid[yv == 1])) if yv.sum() else 0.5

    if "is_fraud" in test:  # simulated data: we also know the real fraud label
        risk = np.array([ml_risk_from_genuine_prob(v, p_ref) for v in p_test])
        metrics["fraud_roc_auc"] = float(roc_auc_score(test["is_fraud"], risk))
        metrics["fraud_pr_auc"] = float(average_precision_score(test["is_fraud"], risk))

    # SHAP values come built into LightGBM (pred_contrib=True) - no extra library needed.
    sample = test[features].sample(min(5000, len(test)), random_state=0)
    contrib = model.predict(sample, pred_contrib=True, num_iteration=model.best_iteration)[:, :-1]
    shap_importance = dict(sorted(zip(features, np.abs(contrib).mean(0).round(5).tolist()),
                                  key=lambda kv: -kv[1]))

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(str(config.MODELS_DIR / f"{a.model_name}.txt"), num_iteration=model.best_iteration)
    meta = {"features": features, "categorical": [c for c in categorical if c in features], "p_ref": p_ref,
            "data": str(path), "metrics": metrics, "shap_mean_abs": shap_importance}
    (config.MODELS_DIR / f"{a.model_name}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved models/{a.model_name}.txt")
    print(json.dumps(metrics, indent=2))
    print("top features by mean |SHAP|:", list(shap_importance)[:6])


if __name__ == "__main__":
    main()
