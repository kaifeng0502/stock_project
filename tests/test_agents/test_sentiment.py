import app.agents.sentiment as sentiment
from app.schemas import SentimentReport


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


def test_sentiment_run_returns_report(monkeypatch):
    canned = SentimentReport(events=["业绩预告超预期"], sentiment="利多", intensity=0.7)
    monkeypatch.setattr(sentiment, "get_llm", lambda node: FakeLLM(canned))
    state = {"raw_news": [{"title": "业绩预告"}]}
    result = sentiment.run(state)
    assert result == {"sentiment_report": canned}


def test_sentiment_run_flags_insufficient_news(monkeypatch):
    canned = SentimentReport(events=[], sentiment="中性", intensity=0.0, data_sufficient=False)
    monkeypatch.setattr(sentiment, "get_llm", lambda node: FakeLLM(canned))
    result = sentiment.run({"raw_news": []})
    assert result["sentiment_report"].data_sufficient is False
