import eval.batch_runner as batch_runner

def test_run_weekly_batch_covers_full_pool(monkeypatch):
    calls = []

    def fake_run_ablation(stock_code, stock_name, db_path, checkpoint_path, repeats=3, run_mode="ablation"):
        calls.append(stock_code)
        return {"full": {"actions": ["买入"] * 3, "consistency": 1.0}}

    monkeypatch.setattr(batch_runner, "run_ablation_for_stock", fake_run_ablation)

    pool = [("600519", "贵州茅台"), ("000001", "平安银行")]
    summary = batch_runner.run_weekly_batch(pool, db_path="x.db", checkpoint_path="y.db")

    assert set(calls) == {"600519", "000001"}
    assert set(summary.keys()) == {"600519", "000001"}
    assert summary["600519"]["full"]["consistency"] == 1.0


def test_run_weekly_batch_tags_runs_as_batch_mode(monkeypatch):
    run_modes = []

    def fake_run_ablation(stock_code, stock_name, db_path, checkpoint_path, repeats=3, run_mode="ablation"):
        run_modes.append(run_mode)
        return {"full": {"actions": ["买入"] * 3, "consistency": 1.0}}

    monkeypatch.setattr(batch_runner, "run_ablation_for_stock", fake_run_ablation)

    pool = [("600519", "贵州茅台"), ("000001", "平安银行")]
    batch_runner.run_weekly_batch(pool, db_path="x.db", checkpoint_path="y.db")

    assert run_modes == ["batch", "batch"]
