import app.memory as memory
from app.db import get_conn, insert_run, insert_pending_outcome, update_outcome_backfill


def test_build_past_decisions_returns_none_when_no_history(tmp_path):
    db_path = str(tmp_path / "test.db")
    result = memory.build_past_decisions("600519", db_path)
    assert result is None


def test_build_past_decisions_formats_hit_and_miss(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id_1 = insert_run(conn, stock_code="600519", stock_name="贵州茅台", created_at="2026-05-10T00:00:00",
                               final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success")
        insert_pending_outcome(conn, run_id_1, "买入", 0.8, "2026-05-10T00:00:00")
        update_outcome_backfill(conn, run_id_1, alpha_t20=-0.042, hit_t20=0, backfilled_at="2026-06-10T00:00:00")

        run_id_2 = insert_run(conn, stock_code="600519", stock_name="贵州茅台", created_at="2026-04-01T00:00:00",
                               final_action="卖出", confidence=0.6, run_mode="user", variant="full", status="success")
        insert_pending_outcome(conn, run_id_2, "卖出", 0.6, "2026-04-01T00:00:00")
        update_outcome_backfill(conn, run_id_2, alpha_t20=-0.03, hit_t20=1, backfilled_at="2026-05-01T00:00:00")

    result = memory.build_past_decisions("600519", db_path)
    assert "错误" in result
    assert "正确" in result
    assert "2026-05-10" in result
