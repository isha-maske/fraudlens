import random

from fraudlens_core.graph.pagerank import personalized_pagerank
from fraudlens_core.graph.union_find import UnionFind
from fraudlens_core.sketches.bloom import BloomFilter
from fraudlens_core.sketches.count_min import CountMinSketch, HeavyHitters
from fraudlens_core.sketches.hyperloglog import HyperLogLog


def test_bloom_no_false_negatives_and_fp_rate():
    bf = BloomFilter(10_000, 0.01)
    items = [f"ip-{i}" for i in range(10_000)]
    for it in items:
        bf.add(it)
    assert all(it in bf for it in items)                  # never a false negative
    fps = sum(f"other-{i}" in bf for i in range(20_000))
    assert fps / 20_000 < 0.02                             # close to the 1% target


def test_cms_never_underestimates_and_respects_bound():
    cms = CountMinSketch(epsilon=0.001, delta=0.01)
    rng = random.Random(0)
    truth = {}
    for _ in range(50_000):
        k = f"ip{int(rng.paretovariate(1.2))}"
        truth[k] = truth.get(k, 0) + 1
        cms.add(k)
    for k, v in truth.items():
        est = cms.estimate(k)
        assert est >= v
        assert est - v <= cms.error_bound() + 1


def test_heavy_hitters_finds_the_top_ip():
    hh = HeavyHitters(k=5)
    for i in range(5000):
        hh.add("bot-ip" if i % 3 == 0 else f"user-{i}")
    assert hh.top()[0][0] == "bot-ip"


def test_hyperloglog_error():
    h = HyperLogLog(p=14)
    for i in range(100_000):
        h.add(f"device-{i}")
    assert abs(h.count() - 100_000) / 100_000 < 0.03


def test_hyperloglog_merge():
    a, b = HyperLogLog(12), HyperLogLog(12)
    for i in range(5000):
        a.add(i)
    for i in range(2500, 7500):
        b.add(i)
    a.merge(b)
    assert abs(a.count() - 7500) / 7500 < 0.05


def test_union_find_groups():
    uf = UnionFind()
    uf.union("d1", "ip1")
    uf.union("d2", "ip1")
    uf.union("d3", "ip2")
    groups = sorted(sorted(g) for g in uf.groups().values())
    assert groups == [["d1", "d2", "ip1"], ["d3", "ip2"]]


def test_pagerank_spreads_from_seed():
    edges = [("bad", "x", 1), ("x", "y", 1), ("far1", "far2", 1)]
    pr = personalized_pagerank(edges, seeds=["bad"])
    assert pr["x"] > pr["y"] > pr["far1"]
    assert pr["far1"] == 0
