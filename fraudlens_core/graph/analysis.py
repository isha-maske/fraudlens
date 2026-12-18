"""Graph analysis shared by the live graph job and the offline evaluation.

Graph: bipartite, IP nodes <-> device nodes (device_key = device|os|user_agent),
edge weight = number of clicks.

Steps
1. Union-Find -> connected components (clusters).
2. Cluster rules:
     farm      : >= FARM_MIN_DEVICES devices and >= FARM_DEVICES_PER_IP devices per IP
     rotation  : contains a device seen on >= ROTATION_MIN_IPS different IPs
3. Personalized PageRank seeded from IPs that the ML + anomaly detectors already
   consider risky -> suspicion spreads to IPs that share devices with them.
4. graph_score(ip) = max(1.0 if in a flagged cluster, normalised PageRank)
"""
from collections import defaultdict

import pandas as pd

from .pagerank import normalise_scores, personalized_pagerank
from .union_find import UnionFind

FARM_MIN_DEVICES = 20
FARM_DEVICES_PER_IP = 8
ROTATION_MIN_IPS = 10


def analyse(edges: pd.DataFrame, seed_ips=()):
    """edges: columns ip, device_key, n. Returns (ip_scores: dict, clusters: list[dict])."""
    uf = UnionFind()
    dev_ips = defaultdict(set)
    weighted = []
    for ip, dk, n in edges[["ip", "device_key", "n"]].itertuples(index=False):
        a, b = f"ip:{ip}", f"dev:{dk}"
        uf.union(a, b)
        dev_ips[b].add(a)
        weighted.append((a, b, float(n)))

    clicks_per_node = defaultdict(float)
    for a, b, w in weighted:
        clicks_per_node[a] += w

    clusters, flagged_ips = [], set()
    for cid, (root, members) in enumerate(uf.groups().items()):
        ips = [m for m in members if m.startswith("ip:")]
        devs = [m for m in members if m.startswith("dev:")]
        max_ips_per_dev = max((len(dev_ips[d]) for d in devs), default=0)
        n_ips, n_devs = len(ips), len(devs)
        reasons = []
        if n_devs >= FARM_MIN_DEVICES and n_devs / max(n_ips, 1) >= FARM_DEVICES_PER_IP:
            reasons.append("farm")
        if max_ips_per_dev >= ROTATION_MIN_IPS:
            reasons.append("ip_rotation")
        if reasons:
            flagged_ips.update(ips)
        if n_ips + n_devs >= 3 or reasons:   # skip trivial 1-IP/1-device pairs
            clusters.append({
                "cluster_key": root, "n_ips": n_ips, "n_devices": n_devs,
                "n_clicks": int(sum(clicks_per_node[i] for i in ips)),
                "devices_per_ip": round(n_devs / max(n_ips, 1), 3),
                "max_ips_per_device": max_ips_per_dev,
                "flag": ",".join(reasons) or None,
                "ips": [int(i[3:]) for i in ips],
            })

    seeds = [f"ip:{ip}" for ip in seed_ips]
    ppr = normalise_scores(personalized_pagerank(weighted, seeds)) if seeds else {}
    scores = {}
    for node in uf.parent:
        if node.startswith("ip:"):
            s = max(1.0 if node in flagged_ips else 0.0, ppr.get(node, 0.0))
            scores[int(node[3:])] = s
    return scores, clusters
