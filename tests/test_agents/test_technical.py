import app.agents.technical as technical
from app.schemas import TechnicalReport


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


def test_technical_run_reads_precomputed_indicators(monkeypatch):
    canned = TechnicalReport(trend_summary="短期均线上穿", signals=["MA5上穿MA20", "RSI处于中性区间"])
    monkeypatch.setattr(technical, "get_llm", lambda node: FakeLLM(canned))
    state = {"indicators": {"ma5": [10.0, 10.2], "rsi14": [55.0]}}
    result = technical.run(state)
    assert result == {"technical_report": canned}
