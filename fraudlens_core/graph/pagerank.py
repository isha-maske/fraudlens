"""Personalized PageRank by power iteration (written from scratch).

PR = alpha * PR * P + (1 - alpha) * s
where P is the row-normalised adjacency matrix and s is the "seed" vector
(1 on known-fraud nodes). Suspicion flows from fraudsters to whatever they connect to.
Dangling nodes (no edges) send their mass back to the seed vector.
"""
from collections import defaultdict


def personalized_pagerank(edges, seeds, alpha: float = 0.85, iters: int = 50, tol: float = 1e-8):
    """edges: iterable of (u, v, weight) treated as undirected. seeds: iterable of nodes."""
    nbrs = defaultdict(dict)
    for u, v, w in edges:
        nbrs[u][v] = nbrs[u].get(v, 0) + w
        nbrs[v][u] = nbrs[v].get(u, 0) + w
    nodes = list(nbrs)
    seeds = [s for s in seeds if s in nbrs]
    if not nodes or not seeds:
        return {n: 0.0 for n in nodes}
    s = {n: 0.0 for n in nodes}
    for n in seeds:
        s[n] = 1.0 / len(seeds)
    out_w = {n: sum(nbrs[n].values()) for n in nodes}
    pr = dict(s)
    for _ in range(iters):
        nxt = {n: (1 - alpha) * s[n] for n in nodes}
        dangling = 0.0
        for u in nodes:
            if out_w[u] == 0:
                dangling += pr[u]
                continue
            share = alpha * pr[u] / out_w[u]
            for v, w in nbrs[u].items():
                nxt[v] += share * w
        if dangling:
            for n in seeds:
                nxt[n] += alpha * dangling / len(seeds)
        diff = sum(abs(nxt[n] - pr[n]) for n in nodes)
        pr = nxt
        if diff < tol:
            break
    return pr


def normalise_scores(pr: dict) -> dict:
    """Scale to [0, 1] so it can be combined with other risk scores."""
    if not pr:
        return {}
    hi = max(pr.values())
    return {k: (v / hi if hi > 0 else 0.0) for k, v in pr.items()}
