import datetime
import eval.backfill as backfill
from app.db import get_conn, insert_run, insert_pending_outcome

def _iso_days_ago(days):
    return (datetime.datetime.utcnow() - datetime.timedelta(days=days)).isoformat()

def test_backfill_updates_due_outcomes(monkeypatch, tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(conn, stock_code="600519", stock_name="贵州茅台", created_at=_iso_days_ago(25),
                             final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success")
        insert_pending_outcome(conn, run_id, "买入", 0.8, _iso_days_ago(25))

    stock_hist = [{"date": f"d{i}", "close": 100.0 + i, "volume": 1000.0} for i in range(30)]
    bench_hist = [{"date": f"d{i}", "close": 100.0 + i * 0.5, "volume": 1000.0} for i in range(30)]

    def fake_fetch_price_history(code, months=2):
        if code == "600519":
            return stock_hist
        if code == "000300":
            return bench_hist
        raise AssertionError(f"unexpected code {code}")

    monkeypatch.setattr(backfill, "fetch_price_history", fake_fetch_price_history)

    updated = backfill.backfill_due_outcomes(db_path, industry_index_map={})

    assert updated == 1
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM decision_outcomes WHERE run_id = ?", (run_id,)).fetchone()
        assert row["backfilled_at"] is not None
        assert row["alpha_t20"] is not None
        assert row["hit_t20"] in (0, 1)


def test_backfill_skips_outcomes_not_yet_due(tmp_path):
    db_path = str(tmp_path / "test.db")
    with get_conn(db_path) as conn:
        run_id = insert_run(conn, stock_code="600519", stock_name="贵州茅台", created_at=_iso_days_ago(2),
                             final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success")
        insert_pending_outcome(conn, run_id, "买入", 0.8, _iso_days_ago(2))

    updated = backfill.backfill_due_outcomes(db_path, industry_index_map={})
    assert updated == 0
