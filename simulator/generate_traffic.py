"""FraudLens traffic simulator.

Generates ad-click traffic in the SAME SCHEMA as the Kaggle TalkingData dataset
(ip, app, device, os, channel, click_time, attributed_time, is_attributed)
plus extra columns: user_agent, is_fraud, fraud_type.

Populations
- normal   : humans. Random (Poisson) timing, varied apps, ~5% of clicks lead to installs.
- bot      : datacenter IPs, clicks at a fixed interval with tiny jitter, one app/channel.
- rotator  : one bot device hopping across a pool of residential-proxy IPs.
- stealth  : harder bots on residential IPs with human-like pace and irregular timing.
- farm     : click farm - many devices behind a few IPs, semi-regular timing, few apps.

Usage
  # write a CSV (for training / offline evaluation)
  python -m simulator.generate_traffic --out data/raw/sim_train.csv --hours 3 --seed 1

  # stream live to the Go ingest service (real-time speed by default)
  python -m simulator.generate_traffic --stream http://localhost:8080/events --hours 1
"""
import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ANDROID = ["9", "10", "11", "12", "13", "14"]
MODELS = ["SM-G991B", "Redmi Note 10", "Pixel 6", "CPH2219", "V2027", "RMX3085", "M2101K6G", "SM-A515F"]


def zipf_choice(rng, ids, size, a=1.1):
    ranks = np.arange(1, len(ids) + 1)
    p = 1.0 / ranks**a
    p /= p.sum()
    return rng.choice(ids, size=size, p=p)


def make_ua(rng):
    return (f"Mozilla/5.0 (Linux; Android {rng.choice(ANDROID)}; {rng.choice(MODELS)}) "
            f"AppleWebKit/537.36 Chrome/{rng.integers(100, 125)}.0.{rng.integers(1000, 6000)}.{rng.integers(10, 200)} Mobile")


def regular_times(rng, start, end, interval, jitter_frac):
    n = max(1, int((end - start) / interval))
    gaps = rng.normal(interval, interval * jitter_frac, size=n).clip(min=0.5)
    t = start + np.cumsum(gaps)
    return t[t < end]


def simulate(hours=2.0, n_users=4000, n_bots=50, n_rotators=8, n_farms=4, n_stealth=60, seed=42,
             start="2026-01-05 09:00:00"):
    rng = np.random.default_rng(seed)
    D = hours * 3600
    apps = np.arange(1, 401)
    channels = np.arange(100, 470)
    oses = np.arange(1, 61)
    ua_pool = [make_ua(rng) for _ in range(20)]  # shared by bot scripts
    frames = []

    def device_ids(size):
        r = rng.random(size)
        return np.where(r < 0.7, 1, np.where(r < 0.95, 2, rng.integers(3, 3000, size)))

    # ---------- normal users ----------
    user_ips = rng.choice(np.arange(1, 300000), size=int(n_users * 0.7), replace=False)
    for u in range(n_users):
        rate_per_hour = rng.lognormal(np.log(5), 0.8)
        n = rng.poisson(rate_per_hour * hours)
        if n == 0:
            continue
        t = np.sort(rng.uniform(0, D, n))
        fav = zipf_choice(rng, apps, 3)
        app = np.where(rng.random(n) < 0.8, rng.choice(fav, n), zipf_choice(rng, apps, n))
        attributed = (rng.random(n) < 0.05).astype(int)
        frames.append(pd.DataFrame({
            "t": t, "ip": rng.choice(user_ips), "app": app,
            "device": device_ids(1)[0], "os": zipf_choice(rng, oses, 1)[0],
            "channel": zipf_choice(rng, channels, n), "user_agent": make_ua(rng),
            "is_attributed": attributed, "is_fraud": 0, "fraud_type": "none",
        }))

    target_apps = rng.choice(apps[:60], size=12, replace=False)
    fraud_channels = np.arange(470, 500)

    # ---------- fixed-interval bots on datacenter IPs ----------
    for b in range(n_bots):
        s = rng.uniform(0, D * 0.3)
        e = min(D, s + rng.uniform(0.5, 1.0) * D)
        t = regular_times(rng, s, e, rng.uniform(4, 20), 0.02)
        n = len(t)
        frames.append(pd.DataFrame({
            "t": t, "ip": 900000 + b // 2, "app": rng.choice(target_apps),
            "device": 1, "os": rng.choice(oses[:10]), "channel": rng.choice(fraud_channels),
            "user_agent": rng.choice(ua_pool[:20]),
            "is_attributed": 0, "is_fraud": 1, "fraud_type": "bot",
        }, index=range(n)))

    # ---------- IP-rotating bots (one device, many proxy IPs) ----------
    for r in range(n_rotators):
        pool = 600000 + r * 100 + np.arange(25)
        t = regular_times(rng, rng.uniform(0, D * 0.3), D, rng.uniform(3, 10), 0.10)
        n = len(t)
        frames.append(pd.DataFrame({
            "t": t, "ip": rng.choice(pool, n), "app": rng.choice(target_apps),
            "device": int(rng.integers(3, 3000)), "os": rng.choice(oses[:10]),
            "channel": rng.choice(fraud_channels), "user_agent": rng.choice(ua_pool[:20]),
            "is_attributed": 0, "is_fraud": 1, "fraud_type": "rotator",
        }, index=range(n)))

    # ---------- stealth bots (residential IPs, human-like pace, irregular timing) ----------
    for _ in range(n_stealth):
        t = regular_times(rng, rng.uniform(0, D * 0.3), D, rng.uniform(40, 240), 0.35)
        n = len(t)
        frames.append(pd.DataFrame({
            "t": t, "ip": rng.choice(user_ips), "app": rng.choice(target_apps, n),
            "device": device_ids(1)[0], "os": zipf_choice(rng, oses, 1)[0],
            "channel": rng.choice(fraud_channels, n), "user_agent": make_ua(rng),
            "is_attributed": 0, "is_fraud": 1, "fraud_type": "stealth",
        }, index=range(n)))

    # ---------- click farms (many devices, few IPs) ----------
    for f in range(n_farms):
        farm_ips = 700000 + f * 10 + np.arange(rng.integers(3, 7))
        farm_apps = rng.choice(target_apps, 3, replace=False)
        farm_ch = rng.choice(fraud_channels, 2, replace=False)
        for _ in range(rng.integers(40, 101)):
            t = regular_times(rng, rng.uniform(0, D * 0.2), D, rng.uniform(45, 120), 0.15)
            n = len(t)
            frames.append(pd.DataFrame({
                "t": t, "ip": rng.choice(farm_ips), "app": rng.choice(farm_apps, n),
                "device": int(rng.integers(3, 3000)), "os": rng.choice(oses),
                "channel": rng.choice(farm_ch, n), "user_agent": make_ua(rng),
                "is_attributed": (rng.random(n) < 0.003).astype(int),
                "is_fraud": 1, "fraud_type": "farm",
            }, index=range(n)))

    df = pd.concat(frames, ignore_index=True).sort_values("t", kind="stable").reset_index(drop=True)
    t0 = pd.Timestamp(start, tz="UTC")
    click = t0 + pd.to_timedelta(np.floor(df["t"]), unit="s")
    df["click_time"] = click.dt.strftime("%Y-%m-%d %H:%M:%S")
    delay = pd.to_timedelta(rng.integers(30, 3600, len(df)), unit="s")
    df["attributed_time"] = np.where(df["is_attributed"] == 1,
                                     (click + delay).dt.strftime("%Y-%m-%d %H:%M:%S"), "")
    cols = ["ip", "app", "device", "os", "channel", "click_time", "attributed_time",
            "is_attributed", "user_agent", "is_fraud", "fraud_type"]
    return df[cols]


def stream(df, url, speed=1.0, batch=200):
    """Replay events in (scaled) real time. Event times are re-based to 'now'."""
    import requests

    sess = requests.Session()
    for _ in range(60):                      # wait for the ingest service to come up
        try:
            sess.get(url.rsplit("/", 1)[0] + "/healthz", timeout=2)
            break
        except requests.RequestException:
            print("waiting for ingest service...")
            time.sleep(5)
    ts = pd.to_datetime(df["click_time"], utc=True)
    offset = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()
    base = datetime.now(timezone.utc).replace(microsecond=0)
    new_times = (pd.Timestamp(base) + pd.to_timedelta(offset, unit="s")).strftime("%Y-%m-%d %H:%M:%S")
    records = df.drop(columns=["is_fraud", "fraud_type", "attributed_time", "is_attributed"]).copy()
    records["click_time"] = new_times
    recs = records.to_dict("records")
    t_start = time.time()
    buf, sent = [], 0
    for i, rec in enumerate(recs):
        wait = offset[i] / speed - (time.time() - t_start)
        if wait > 0.2 and buf:
            sess.post(url, data=json.dumps(buf), headers={"Content-Type": "application/json"}, timeout=5)
            sent += len(buf)
            buf = []
        if wait > 0:
            time.sleep(wait)
        buf.append({k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in rec.items()})
        if len(buf) >= batch:
            sess.post(url, data=json.dumps(buf), headers={"Content-Type": "application/json"}, timeout=5)
            sent += len(buf)
            buf = []
            if sent % 10000 < batch:
                print(f"sent {sent:,}/{len(recs):,} events")
    if buf:
        sess.post(url, data=json.dumps(buf), headers={"Content-Type": "application/json"}, timeout=5)
    print(f"done: {len(recs):,} events")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="write CSV here")
    ap.add_argument("--stream", help="POST events to this ingest URL")
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--users", type=int, default=4000)
    ap.add_argument("--bots", type=int, default=50)
    ap.add_argument("--rotators", type=int, default=8)
    ap.add_argument("--farms", type=int, default=4)
    ap.add_argument("--stealth", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loop", action="store_true",
                    help="with --stream: keep going forever, generating a fresh hour of traffic each round")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="replay speed for --stream (1 = real time; >1 compresses wall-clock waits only)")
    a = ap.parse_args()
    df = simulate(a.hours, a.users, a.bots, a.rotators, a.farms, a.stealth, a.seed)
    print(df["fraud_type"].value_counts().to_string())
    if a.out:
        df.to_csv(a.out, index=False)
        print(f"wrote {len(df):,} rows to {a.out}")
    if a.stream:
        rnd = 0
        while True:
            stream(df, a.stream, a.speed)
            if not a.loop:
                break
            rnd += 1
            print(f"loop: starting round {rnd + 1}")
            df = simulate(a.hours, a.users, a.bots, a.rotators, a.farms, a.stealth, a.seed + rnd)


if __name__ == "__main__":
    main()
