"""Hallucination guard for investigation reports.

LLMs sometimes invent or misquote numbers. Before a report is saved, every number it
contains is checked against numbers that actually came back from the tools.

- evidence items naming a known metric are compared with the real cluster stats
- every other number in the summary/evidence must match some number from a tool result
Anything that fails is listed and the report is marked "needs_review".
"""
import re

NUM = re.compile(r"-?\d+(?:\.\d+)?")
IGNORE_SMALL = 3          # numbers like 1, 2, 3 appear in normal sentences
REL_TOL = 0.01


def _numbers(obj, out=None):
    out = set() if out is None else out
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, str):
        out.update(float(x) for x in NUM.findall(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers(v, out)
    return out


def _close(a, b):
    return abs(a - b) <= max(REL_TOL * max(abs(a), abs(b)), 0.006)


def _matches_any(x, pool):
    # allow percentages written as 0.73 or 73
    return any(_close(x, p) or _close(x, p * 100) or _close(x / 100, p) for p in pool)


def verify(report: dict, cluster_stats: dict, tool_outputs: list) -> dict:
    pool = _numbers(tool_outputs) | _numbers(cluster_stats)
    problems = []
    for ev in report.get("evidence", []):
        metric, value = ev.get("metric"), ev.get("value")
        if isinstance(value, str):
            found = NUM.findall(value)
            value = float(found[0]) if found else None
        if value is None:
            continue
        if metric in cluster_stats and isinstance(cluster_stats[metric], (int, float)):
            if not _close(float(value), float(cluster_stats[metric])):
                problems.append(f"{metric}: report says {value}, database says {cluster_stats[metric]}")
        elif not _matches_any(float(value), pool):
            problems.append(f"{metric}={value} not found in any tool result")
    for x in _numbers(report.get("summary", "")):
        if abs(x) > IGNORE_SMALL and not _matches_any(x, pool):
            problems.append(f"summary number {x:g} not found in any tool result")
    return {**report, "verification": {"status": "verified" if not problems else "needs_review",
                                       "problems": problems}}
