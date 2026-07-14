import datetime
import eval.backfill as backfill
from app.db import get_conn, insert_run, insert_pending_outcome

def _iso_days_ago(days):
    return (datetime.datetime.utcnow() - datetime.timedelta(days=days)).isoformat()

def _date_str_days_ago(days):
    return (datetime.datetime.utcnow() - datetime.timedelta(days=days)).strftime("%Y-%m-%d")

def _make_hist(base_close, slope, num_days_back):
    """Ascending-by-date price history spanning from `num_days_back` days ago
    through today (inclusive), mimicking fetch_price_history's chronological
    ordering. Row i's date is (num_days_back - i) days ago."""
    return [
        {"date": _date_str_days_ago(num_days_back - i), "close": base_close + slope * i, "volume": 1000.0}
        for i in range(num_days_back + 1)
    ]

def test_backfill_updates_due_outcomes(monkeypatch, tmp_path):
    db_path = str(tmp_path / "test.db")
    decided_at = _iso_days_ago(25)
    with get_conn(db_path) as conn:
        run_id = insert_run(conn, stock_code="600519", stock_name="贵州茅台", created_at=decided_at,
                             final_action="买入", confidence=0.8, run_mode="user", variant="full", status="success")
        insert_pending_outcome(conn, run_id, "买入", 0.8, decided_at)

    # 35 rows spanning 34 days ago -> today, so the decision date (25 days ago)
    # falls at index 9, not index 0 -- there's padding of older days before it,
    # matching the real "fetched last 2 months as of now" behavior.
    stock_hist = _make_hist(100.0, 1.0, 34)
    bench_hist = _make_hist(100.0, 0.5, 34)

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


def test_return_over_anchors_to_decided_at_not_index_zero():
    """The fetched price_history window is the trailing N months AS OF NOW, not
    as of decided_at -- so it typically contains padding of older days before
    the actual decision date. _return_over must anchor to the first row on or
    after decided_at's date, not to price_history[0]."""
    decided_at = "2026-05-10T00:00:00"
    price_history = [
        {"date": "2026-04-20", "close": 999.0, "volume": 1.0},  # padding, well before decision
        {"date": "2026-04-21", "close": 888.0, "volume": 1.0},  # padding, well before decision
        {"date": "2026-05-09", "close": 777.0, "volume": 1.0},  # padding, day before decision
        {"date": "2026-05-10", "close": 100.0, "volume": 1.0},  # anchor: matches decided_at's date
        {"date": "2026-05-11", "close": 101.0, "volume": 1.0},
        {"date": "2026-05-12", "close": 102.0, "volume": 1.0},
        {"date": "2026-05-13", "close": 103.0, "volume": 1.0},
        {"date": "2026-05-14", "close": 104.0, "volume": 1.0},
        {"date": "2026-05-15", "close": 105.0, "volume": 1.0},  # anchor + 5
    ]

    result = backfill._return_over(price_history, decided_at, 5)

    # Correct: anchored at index 3 (close=100.0), 5 trading days later is index 8 (close=105.0)
    expected = (105.0 - 100.0) / 100.0
    assert result == expected

    # Prove it's NOT using price_history[0] (the old, buggy behavior)
    buggy_using_index_zero = (price_history[5]["close"] - price_history[0]["close"]) / price_history[0]["close"]
    assert result != buggy_using_index_zero
