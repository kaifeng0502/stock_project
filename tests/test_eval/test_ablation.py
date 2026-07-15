import eval.ablation as ablation


def test_run_ablation_calls_each_variant_repeats_times(monkeypatch):
    call_log = []

    def fake_run_analysis(stock_code, stock_name, db_path, checkpoint_path, variant, run_mode):
        call_log.append(variant)
        action_by_variant = {"single_llm": "观望", "no_debate": "买入", "full": "买入"}
        return {"status": "success", "final_decision": type("D", (), {"action": action_by_variant[variant]})()}

    monkeypatch.setattr(ablation, "run_analysis", fake_run_analysis)

    result = ablation.run_ablation_for_stock("600519", "贵州茅台", db_path="x.db", checkpoint_path="y.db", repeats=3)

    assert call_log.count("single_llm") == 3
    assert call_log.count("no_debate") == 3
    assert call_log.count("full") == 3
    assert result["full"]["actions"] == ["买入", "买入", "买入"]
    assert result["full"]["consistency"] == 1.0


def test_run_ablation_defaults_run_mode_to_ablation(monkeypatch):
    run_modes = []

    def fake_run_analysis(stock_code, stock_name, db_path, checkpoint_path, variant, run_mode):
        run_modes.append(run_mode)
        return {"status": "success", "final_decision": type("D", (), {"action": "买入"})()}

    monkeypatch.setattr(ablation, "run_analysis", fake_run_analysis)

    ablation.run_ablation_for_stock("600519", "贵州茅台", db_path="x.db", checkpoint_path="y.db", repeats=1)

    assert run_modes == ["ablation"] * len(ablation.VARIANT_REGISTRY)


def test_run_ablation_passes_through_explicit_run_mode(monkeypatch):
    run_modes = []

    def fake_run_analysis(stock_code, stock_name, db_path, checkpoint_path, variant, run_mode):
        run_modes.append(run_mode)
        return {"status": "success", "final_decision": type("D", (), {"action": "买入"})()}

    monkeypatch.setattr(ablation, "run_analysis", fake_run_analysis)

    ablation.run_ablation_for_stock(
        "600519", "贵州茅台", db_path="x.db", checkpoint_path="y.db", repeats=1, run_mode="batch",
    )

    assert run_modes == ["batch"] * len(ablation.VARIANT_REGISTRY)
