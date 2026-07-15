"""Integration test: the REAL agent node implementations, wired through the
REAL app/graph.py StateGraph, with only the LLM call faked. Every other test
in this suite either fakes each node's `run` function directly
(tests/test_graph.py) or fakes the whole compiled app (tests/test_pipeline.py)
-- neither proves the real nodes actually compose correctly through the real
graph wiring. This test closes that gap for the "full" variant.
"""
from typing import Literal, get_args, get_origin

from pydantic import BaseModel

import app.agents.fundamental as fundamental
import app.agents.risk as risk
import app.agents.technical as technical
import app.agents.sentiment as sentiment
import app.agents.bull as bull
import app.agents.bear as bear
import app.agents.moderator as moderator
import app.agents.manager as manager
import app.agents.risk_review as risk_review
from app.graph import compile_graph
from app.schemas import FinalDecision


def _build_dummy_instance(schema: type[BaseModel]) -> BaseModel:
    values = {}
    for name, field in schema.model_fields.items():
        annotation = field.annotation
        if get_origin(annotation) is Literal:
            values[name] = get_args(annotation)[0]
        elif annotation is str:
            values[name] = "test"
        elif annotation is bool:
            values[name] = True
        elif annotation is float:
            lo = hi = None
            for meta in field.metadata:
                lo = getattr(meta, "ge", lo)
                hi = getattr(meta, "le", hi)
            values[name] = (lo + hi) / 2 if lo is not None and hi is not None else 0.5
        elif get_origin(annotation) is list:
            values[name] = ["test"]
        else:
            raise NotImplementedError(f"_build_dummy_instance: unhandled field type {annotation!r}")
    return schema(**values)


class _FakeMessage:
    def __init__(self, content: str):
        self.content = content


class _FakeStructuredLLM:
    def __init__(self, schema: type[BaseModel]):
        self._schema = schema

    def invoke(self, prompt):
        return _build_dummy_instance(self._schema)


class _FakeLLM:
    def invoke(self, prompt):
        return _FakeMessage("test debate content")

    def with_structured_output(self, schema):
        return _FakeStructuredLLM(schema)


def _fake_get_llm(node_name: str):
    return _FakeLLM()


def test_full_graph_real_nodes_compose_correctly(monkeypatch, tmp_path):
    for module in (fundamental, risk, technical, sentiment, bull, bear, moderator, manager, risk_review):
        monkeypatch.setattr(module, "get_llm", _fake_get_llm)

    app = compile_graph(variant="full", checkpoint_path=str(tmp_path / "ckpt.db"))
    result = app.invoke(
        {
            "stock_code": "600519",
            "stock_name": "贵州茅台",
            "raw_news": [],
            "financial_data": {},
            "price_history": [],
            "indicators": {},
            "past_decisions": None,
            "debate_history": [],
            "debate_round": 0,
        },
        config={"configurable": {"thread_id": "integration-test"}},
    )

    final = result["final_decision"]
    assert isinstance(final, FinalDecision)
    assert result["debate_round"] >= 1
    assert len(result["debate_history"]) >= 2
