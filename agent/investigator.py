"""LLM investigator agent.

Loop (max 6 steps):
  LLM decides which tool to call -> we run it -> result goes back to the LLM
  ... until the LLM returns a JSON report.
Then the verifier checks every number against the tool results and the report is saved
with status "verified" or "needs_review".

LLM: a free local model through Ollama (https://ollama.com):
  ollama pull llama3.1      (or qwen2.5:7b - both support tool calling)

  python -m agent.investigator --latest-flagged
  python -m agent.investigator --cluster-id 12
  python -m agent.investigator --latest-flagged --llm mock                # no Ollama needed
  python -m agent.investigator --latest-flagged --llm mock-hallucinate    # see the verifier catch a lie
"""
import argparse
import json
import re

import requests

from agent.tools import TOOL_SCHEMAS, Database, Tools
from agent.verifier import verify
from fraudlens_core import config

MAX_STEPS = 6
SYSTEM = """You are an ad-fraud investigator. Investigate the cluster you are given using the tools.
Rules:
- Use only numbers that tools returned. Never estimate or invent numbers.
- Call get_cluster_stats first, then look at one or two of the riskiest IPs.
- When finished, reply with ONLY a JSON object:
{"verdict": "fraud" | "suspicious" | "benign",
 "fraud_type": "click_farm" | "bot" | "ip_rotation" | "mixed" | "none",
 "confidence": 0.0-1.0,
 "summary": "2-4 sentences for a human analyst",
 "evidence": [{"metric": "<name from tool output>", "value": <number>, "claim": "<why it matters>"}]}
Signals: devices_per_ip >= 8 suggests a click farm; max_ips_per_device >= 10 suggests IP rotation;
mean_gap_cv near 0 means machine-regular timing; fast_repeat_frac high means rapid repeat clicks."""


def extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))


class OllamaLLM:
    def __init__(self, url=config.OLLAMA_URL, model=config.OLLAMA_MODEL):
        self.url, self.model = url.rstrip("/"), model

    def chat(self, messages):
        r = requests.post(f"{self.url}/api/chat", timeout=180, json={
            "model": self.model, "messages": messages, "tools": TOOL_SCHEMAS,
            "stream": False, "options": {"temperature": 0}})
        r.raise_for_status()
        return r.json()["message"]


class MockLLM:
    """Deterministic stand-in so the pipeline can be tested without a model.
    hallucinate=True deliberately misreports a number to show the verifier working."""

    def __init__(self, hallucinate=False):
        self.hallucinate = hallucinate
        self.step = 0

    def chat(self, messages):
        self.step += 1
        if self.step == 1:
            cid = int(re.search(r"cluster (\d+)", messages[1]["content"]).group(1))
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": "get_cluster_stats", "arguments": {"cluster_id": cid}}}]}
        stats = json.loads(messages[-1]["content"])
        flag = stats.get("flag") or ""
        dpi = stats["devices_per_ip"] * (3 if self.hallucinate else 1)
        ftype = "click_farm" if "farm" in flag else "ip_rotation" if "rotation" in flag else "none"
        report = {
            "verdict": "fraud" if flag else "benign", "fraud_type": ftype,
            "confidence": 0.8 if flag else 0.3,
            "summary": f"Cluster {stats['cluster_id']} links {stats['n_devices']} devices to "
                       f"{stats['n_ips']} IPs ({dpi:g} devices per IP) with {stats['n_clicks']} clicks.",
            "evidence": [
                {"metric": "devices_per_ip", "value": dpi, "claim": "many devices share few IPs"},
                {"metric": "max_ips_per_device", "value": stats["max_ips_per_device"],
                 "claim": "one device hopping across IPs"},
            ],
        }
        return {"role": "assistant", "content": json.dumps(report)}


def investigate(cluster_id: int, tools: Tools, llm) -> dict:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Investigate cluster {cluster_id}."}]
    outputs, stats = [], None
    for _ in range(MAX_STEPS):
        msg = llm.chat(messages)
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if calls:
            for c in calls:
                name = c["function"]["name"]
                args = c["function"].get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                result = tools.call(name, args)
                outputs.append({"tool": name, "args": args, "result": result})
                if name == "get_cluster_stats" and "error" not in result:
                    stats = result
                messages.append({"role": "tool", "content": json.dumps(result, default=str)})
            continue
        try:
            report = extract_json(msg.get("content", ""))
        except ValueError:
            messages.append({"role": "user", "content": "Reply with ONLY the JSON report."})
            continue
        if stats is None:                       # make sure we can verify against real stats
            stats = tools.get_cluster_stats(cluster_id)
            outputs.append({"tool": "get_cluster_stats", "args": {"cluster_id": cluster_id}, "result": stats})
        return verify(report, stats, outputs)
    return {"verdict": "unknown", "summary": "agent did not finish within the step limit",
            "evidence": [], "verification": {"status": "needs_review", "problems": ["step limit"]}}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cluster-id", type=int)
    g.add_argument("--latest-flagged", action="store_true")
    ap.add_argument("--llm", choices=["ollama", "mock", "mock-hallucinate"], default="ollama")
    a = ap.parse_args()

    tools = Tools(Database(config.PG_READONLY_DSN))
    writer = Database(config.PG_DSN)
    cid = a.cluster_id
    if a.latest_flagged:
        rows = writer.query("SELECT cluster_id FROM clusters WHERE flag IS NOT NULL "
                            "ORDER BY cluster_id DESC LIMIT 1")
        if not rows:
            raise SystemExit("no flagged clusters yet - is the graph job running?")
        cid = rows[0]["cluster_id"]
    llm = {"ollama": OllamaLLM, "mock": MockLLM,
           "mock-hallucinate": lambda: MockLLM(hallucinate=True)}[a.llm]()
    report = investigate(cid, tools, llm)
    with writer.conn.cursor() as cur:
        cur.execute("INSERT INTO reports (cluster_id, report, status) VALUES (%s, %s, %s)",
                    (cid, json.dumps(report), report["verification"]["status"]))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
