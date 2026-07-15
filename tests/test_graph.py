from app.graph import compile_graph
import app.agents.fundamental as fundamental
import app.agents.risk as risk
import app.agents.technical as technical
import app.agents.sentiment as sentiment
import app.agents.bull as bull
import app.agents.bear as bear
import app.agents.moderator as moderator
import app.agents.manager as manager
import app.agents.risk_review as risk_review
import app.agents.single_llm as single_llm


def _install_fake_full_flow(monkeypatch):
    monkeypatch.setattr(fundamental, "run", lambda state: {"fundamental_report": "F"})
    monkeypatch.setattr(risk, "run", lambda state: {"risk_report": "R"})
    monkeypatch.setattr(technical, "run", lambda state: {"technical_report": "T"})
    monkeypatch.setattr(sentiment, "run", lambda state: {"sentiment_report": "S"})

    def fake_bull(state):
        history = state.get("debate_history", [])
        return {"debate_history": history + [{"round": state.get("debate_round", 0) + 1, "role": "bull", "content": "b"}]}

    def fake_bear(state):
        history = state.get("debate_history", [])
        return {"debate_history": history + [{"round": state.get("debate_round", 0) + 1, "role": "bear", "content": "b"}]}

    def fake_moderator(state):
        round_ = state.get("debate_round", 0) + 1
        return {"debate_round": round_, "should_continue_debate": round_ < 2}

    monkeypatch.setattr(bull, "run", fake_bull)
    monkeypatch.setattr(bear, "run", fake_bear)
    monkeypatch.setattr(moderator, "run", fake_moderator)
    monkeypatch.setattr(manager, "run", lambda state: {"preliminary_decision": {"action": "买入", "confidence": 0.8, "reasoning": "r"}})
    monkeypatch.setattr(risk_review, "run", lambda state: {
        "risk_review": {"verdict": "通过", "comments": "ok"},
        "final_decision": {"action": "买入", "confidence": 0.8, "reasoning": "r"},
    })


def test_full_graph_converges_after_two_rounds(monkeypatch, tmp_path):
    _install_fake_full_flow(monkeypatch)
    app = compile_graph(variant="full", checkpoint_path=str(tmp_path / "ckpt.db"))
    result = app.invoke(
        {"stock_code": "600519", "debate_history": [], "debate_round": 0},
        config={"configurable": {"thread_id": "t1"}},
    )
    assert result["debate_round"] == 2
    assert result["final_decision"]["action"] == "买入"
    assert len(result["debate_history"]) == 4  # 2轮 * (bull+bear)


def test_no_debate_variant_skips_bull_bear(monkeypatch, tmp_path):
    _install_fake_full_flow(monkeypatch)

    def risk_review_should_not_be_called(state):
        raise AssertionError("risk_review must be unreachable in the no_debate variant")

    monkeypatch.setattr(risk_review, "run", risk_review_should_not_be_called)

    app = compile_graph(variant="no_debate", checkpoint_path=str(tmp_path / "ckpt2.db"))
    result = app.invoke(
        {"stock_code": "600519", "debate_history": [], "debate_round": 0},
        config={"configurable": {"thread_id": "t2"}},
    )
    assert result["debate_history"] == []
    final = result["final_decision"]
    # §11.3: no_debate skips both the debate AND the risk review -- the
    # preliminary decision from `manager` passes straight through as final
    # (finalize_without_review.run returns a real FinalDecision instance).
    assert final.action == "买入"
    assert final.confidence == 0.8
    assert final.reasoning == "r"


def test_single_llm_variant_bypasses_everything(monkeypatch, tmp_path):
    monkeypatch.setattr(single_llm, "run", lambda state: {"final_decision": {"action": "观望", "confidence": 0.4, "reasoning": "r"}})
    app = compile_graph(variant="single_llm", checkpoint_path=str(tmp_path / "ckpt3.db"))
    result = app.invoke({"stock_code": "600519"}, config={"configurable": {"thread_id": "t3"}})
    assert result["final_decision"]["action"] == "观望"
