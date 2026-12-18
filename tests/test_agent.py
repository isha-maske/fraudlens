import pytest

from agent.investigator import MockLLM, investigate
from agent.sql_guard import UnsafeSQL, validate
from agent.tools import Tools


class FakeDB:
    def query(self, sql, params=()):
        if "FROM clusters" in sql:
            return [{"cluster_id": 7, "flag": "farm", "n_ips": 4, "n_devices": 88, "n_clicks": 5120,
                     "devices_per_ip": 22.0, "max_ips_per_device": 1}]
        if "cluster_members" in sql:
            return [{"ip": 700001, "risk": 0.91, "events": 140, "mean_gap_cv": 0.12,
                     "fast_repeat_frac": 0.0, "uniq_devices": 25}]
        return []


def test_sql_guard_allows_select_and_adds_limit():
    out = validate("SELECT ip, risk FROM ip_risk WHERE risk > 0.7")
    assert "LIMIT 200" in out


@pytest.mark.parametrize("bad", [
    "DROP TABLE ip_risk",
    "DELETE FROM alerts",
    "SELECT * FROM ip_risk; DROP TABLE alerts",
    "SELECT * FROM pg_shadow",
    "UPDATE ip_risk SET risk = 0",
])
def test_sql_guard_blocks_dangerous_sql(bad):
    with pytest.raises(UnsafeSQL):
        validate(bad)


def test_agent_report_is_verified():
    report = investigate(7, Tools(FakeDB()), MockLLM())
    assert report["verdict"] == "fraud"
    assert report["verification"]["status"] == "verified"


def test_verifier_catches_hallucinated_number():
    report = investigate(7, Tools(FakeDB()), MockLLM(hallucinate=True))
    assert report["verification"]["status"] == "needs_review"
    assert any("devices_per_ip" in p for p in report["verification"]["problems"])
