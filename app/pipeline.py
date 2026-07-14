import datetime

from app.data.akshare_client import fetch_news, fetch_financial_data, fetch_price_history, DataFetchError
from app.data.indicators import compute_indicators
from app.memory import build_past_decisions
from app.graph import compile_graph
from app.db import get_conn, insert_run, insert_details, insert_pending_outcome


def _to_jsonable(value):
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    return value


def run_analysis(stock_code: str, stock_name: str, db_path: str, checkpoint_path: str,
                  variant: str = "full", run_mode: str = "user") -> dict:
    created_at = datetime.datetime.utcnow().isoformat()

    try:
        raw_news = fetch_news(stock_code)
        financial_data = fetch_financial_data(stock_code)
        price_history = fetch_price_history(stock_code)
    except DataFetchError as exc:
        with get_conn(db_path) as conn:
            run_id = insert_run(
                conn, stock_code=stock_code, stock_name=stock_name, created_at=created_at,
                final_action=None, confidence=None, run_mode=run_mode, variant=variant, status="failed",
            )
        return {"status": "failed", "error": str(exc), "run_id": run_id}

    indicators = compute_indicators(price_history)
    past_decisions = build_past_decisions(stock_code, db_path)

    initial_state = {
        "stock_code": stock_code, "stock_name": stock_name,
        "raw_news": raw_news, "financial_data": financial_data,
        "price_history": price_history, "indicators": indicators,
        "past_decisions": past_decisions, "debate_history": [], "debate_round": 0,
    }

    app = compile_graph(variant=variant, checkpoint_path=checkpoint_path)
    result = app.invoke(initial_state, config={"configurable": {"thread_id": f"{stock_code}-{created_at}"}})

    final = result["final_decision"]
    final_action = final["action"] if isinstance(final, dict) else final.action
    final_confidence = final["confidence"] if isinstance(final, dict) else final.confidence
    final_reasoning = final["reasoning"] if isinstance(final, dict) else final.reasoning

    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code=stock_code, stock_name=stock_name, created_at=created_at,
            final_action=final_action, confidence=final_confidence,
            run_mode=run_mode, variant=variant, status="success",
        )
        insert_details(
            conn, run_id,
            fundamental_report=_to_jsonable(result.get("fundamental_report")),
            risk_report=_to_jsonable(result.get("risk_report")),
            technical_report=_to_jsonable(result.get("technical_report")),
            sentiment_report=_to_jsonable(result.get("sentiment_report")),
            debate_history=_to_jsonable(result.get("debate_history", [])),
            preliminary_decision=_to_jsonable(result.get("preliminary_decision")),
            risk_review=_to_jsonable(result.get("risk_review")),
            reasoning=final_reasoning, token_cost=None, latency_ms=None,
            debate_rounds=result.get("debate_round", 0),
        )
        insert_pending_outcome(conn, run_id, final_action, final_confidence, created_at)

    return {"status": "success", "run_id": run_id, "final_decision": final}
