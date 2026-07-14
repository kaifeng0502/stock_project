import app.agents.fundamental as fundamental
from app.schemas import FundamentalReport


class FakeStructuredLLM:
    def __init__(self, report):
        self._report = report
    def invoke(self, prompt):
        assert "只允许引用" in prompt or "禁止自行计算" in prompt
        return self._report


class FakeLLM:
    def __init__(self, report):
        self._report = report
    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._report)


def test_fundamental_run_returns_report(monkeypatch):
    canned = FundamentalReport(
        valuation_summary="PE处于历史中位数",
        profitability_trend="营收增速放缓",
        industry_position="行业龙头",
    )
    monkeypatch.setattr(fundamental, "get_llm", lambda node: FakeLLM(canned))
    state = {"financial_data": {"pe": 25.3, "roe": 0.18}}
    result = fundamental.run(state)
    assert result == {"fundamental_report": canned}
