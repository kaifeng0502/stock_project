import app.agents.risk as risk
from app.schemas import RiskReport

class FakeStructuredLLM:
    def __init__(self, report):
        self._report = report
    def invoke(self, prompt):
        return self._report

class FakeLLM:
    def __init__(self, report):
        self._report = report
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._report)

def test_risk_run_uses_financial_data_and_raw_news_only(monkeypatch):
    canned = RiskReport(risk_points=["商誉减值风险", "行业政策收紧"])
    captured = {}
    def fake_get_llm(node):
        assert node == "risk"
        return FakeLLM(canned)
    monkeypatch.setattr(risk, "get_llm", fake_get_llm)
    state = {"financial_data": {"goodwill": 1e8}, "raw_news": [{"title": "监管新规"}]}
    result = risk.run(state)
    assert result == {"risk_report": canned}
