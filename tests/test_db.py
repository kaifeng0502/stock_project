import pytest

from app.db import (
    get_conn, insert_run, insert_details, insert_pending_outcome,
    fetch_recent_outcomes, fetch_pending_outcomes, update_outcome_backfill,
)

def test_insert_and_fetch_recent_outcomes(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code="600519", stock_name="贵州茅台", created_at="2026-05-10T00:00:00",
            final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success",
        )
        insert_details(conn, run_id, fundamental_report="F", risk_report="R",
                        technical_report="T", sentiment_report="S",
                        debate_history=[{"round": 1, "role": "bull", "content": "x"}],
                        preliminary_decision={"action": "买入", "confidence": 0.8, "reasoning": "y"},
                        risk_review={"verdict": "通过", "comments": "ok"},
                        reasoning="y", token_cost=100.0, latency_ms=2000.0, debate_rounds=1)
        insert_pending_outcome(conn, run_id, "买入", 0.8, "2026-05-10T00:00:00")
        update_outcome_backfill(conn, run_id, alpha_t20=-0.042, hit_t20=0, backfilled_at="2026-06-10T00:00:00")

    with get_conn(db_path) as conn:
        rows = fetch_recent_outcomes(conn, "600519", limit=5)
        assert len(rows) == 1
        assert rows[0]["alpha_t20"] == -0.042

def test_fetch_pending_outcomes_filters_by_age(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code="000001", stock_name="平安银行", created_at="2000-01-01T00:00:00",
            final_action="观望", confidence=0.5, run_mode="user", variant="full", status="success",
        )
        insert_pending_outcome(conn, run_id, "观望", 0.5, "2000-01-01T00:00:00")

    with get_conn(db_path) as conn:
        pending = fetch_pending_outcomes(conn, older_than_days=20)
        assert len(pending) == 1
        assert pending[0]["stock_code"] == "000001"


def test_fetch_pending_outcomes_excludes_recent_decisions(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code="000002", stock_name="万科A", created_at="2026-07-12T00:00:00",
            final_action="观望", confidence=0.5, run_mode="user", variant="full", status="success",
        )
        # decided 2 days ago, well short of the 20-day threshold
        insert_pending_outcome(conn, run_id, "观望", 0.5, "2026-07-12T00:00:00")

    with get_conn(db_path) as conn:
        pending = fetch_pending_outcomes(conn, older_than_days=20)
        assert pending == []


def test_fetch_recent_outcomes_excludes_not_yet_backfilled(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code="600519", stock_name="贵州茅台", created_at="2026-05-10T00:00:00",
            final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success",
        )
        insert_pending_outcome(conn, run_id, "买入", 0.8, "2026-05-10T00:00:00")
        # backfilled_at intentionally left NULL

    with get_conn(db_path) as conn:
        rows = fetch_recent_outcomes(conn, "600519", limit=5)
        assert rows == []


def test_fetch_pending_outcomes_excludes_already_backfilled(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code="000001", stock_name="平安银行", created_at="2000-01-01T00:00:00",
            final_action="观望", confidence=0.5, run_mode="user", variant="full", status="success",
        )
        insert_pending_outcome(conn, run_id, "观望", 0.5, "2000-01-01T00:00:00")
        update_outcome_backfill(conn, run_id, backfilled_at="2026-06-10T00:00:00")

    with get_conn(db_path) as conn:
        pending = fetch_pending_outcomes(conn, older_than_days=20)
        assert pending == []


def test_insert_details_rejects_unknown_column(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code="600519", stock_name="贵州茅台", created_at="2026-05-10T00:00:00",
            final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success",
        )
        with pytest.raises(ValueError, match="not_a_real_column"):
            insert_details(conn, run_id, not_a_real_column="x")


def test_update_outcome_backfill_rejects_unknown_column(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(
            conn, stock_code="000001", stock_name="平安银行", created_at="2000-01-01T00:00:00",
            final_action="观望", confidence=0.5, run_mode="user", variant="full", status="success",
        )
        insert_pending_outcome(conn, run_id, "观望", 0.5, "2000-01-01T00:00:00")
        with pytest.raises(ValueError, match="drop table"):
            update_outcome_backfill(conn, run_id, **{"drop table": "x"})
