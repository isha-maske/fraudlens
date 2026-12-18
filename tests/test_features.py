"""The most important test: online (Redis) features must equal offline (pandas) features.
If they differ, the model sees different numbers in production than in training
(training/serving skew)."""
import fakeredis
import numpy as np
import pandas as pd

from fraudlens_core.features.click_features import BEHAVIOUR_FEATURES, build_click_features
from fraudlens_core.features.online_store import OnlineFeatureStore
from fraudlens_core.features.window_features import build_window_features
from simulator.generate_traffic import simulate


def small_sample():
    return simulate(hours=0.5, n_users=150, n_bots=4, n_rotators=1, n_farms=1, n_stealth=3, seed=3)


def test_online_matches_offline():
    df = small_sample()
    off = build_click_features(df)
    store = OnlineFeatureStore(fakeredis.FakeRedis())
    rows = []
    for r in off.itertuples(index=False):
        rows.append(store.update_and_get(r.ip, r.app, r.device, r.os, r.channel, int(r.ts)))
    on = pd.DataFrame(rows)
    for col in BEHAVIOUR_FEATURES:
        np.testing.assert_allclose(on[col].to_numpy(), off[col].to_numpy(), rtol=1e-6, atol=1e-6,
                                   err_msg=col)


def test_bots_have_low_gap_cv():
    off = build_click_features(small_sample())
    bot_cv = off.loc[(off.fraud_type == "bot") & (off.gap_n >= 5), "gap_cv"].median()
    human_cv = off.loc[(off.fraud_type == "none") & (off.gap_n >= 5), "gap_cv"].median()
    assert bot_cv < 0.3 < human_cv


def test_window_features_shape():
    win = build_window_features(build_click_features(small_sample()))
    assert {"events", "uniq_devices", "mean_gap_cv"} <= set(win.columns)
    assert (win["devices_per_event"] <= 1).all()


def test_duplicate_events_are_ignored():
    store = OnlineFeatureStore(fakeredis.FakeRedis())
    first = store.update_and_get(1, 2, 1, 3, 100, 1_000_000, event_id="abc")
    dup = store.update_and_get(1, 2, 1, 3, 100, 1_000_000, event_id="abc")
    nxt = store.update_and_get(1, 2, 1, 3, 100, 1_000_005, event_id="def")
    assert first["ip_cnt"] == 1 and dup is None and nxt["ip_cnt"] == 2
