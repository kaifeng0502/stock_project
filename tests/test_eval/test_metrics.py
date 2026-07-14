from eval.metrics import hit_rate, brier_score, consistency_rate

def _make_rows(n_hit, n_miss):
    rows = []
    for _ in range(n_hit):
        rows.append({"action": "买入", "confidence": 0.8, "alpha_t20": 0.05})
    for _ in range(n_miss):
        rows.append({"action": "买入", "confidence": 0.8, "alpha_t20": -0.02})
    return rows

def test_hit_rate_below_sample_threshold_returns_none():
    rows = _make_rows(5, 2)
    assert hit_rate(rows, "t20") is None

def test_hit_rate_computes_correct_ratio_above_threshold():
    rows = _make_rows(21, 9)
    assert hit_rate(rows, "t20") == 0.7

def test_brier_score_perfect_calibration_is_zero():
    rows = [{"action": "买入", "confidence": 1.0, "alpha_t20": 0.03} for _ in range(30)]
    assert brier_score(rows, "t20") == 0.0

def test_consistency_rate_majority_ratio():
    assert consistency_rate(["买入", "买入", "卖出"]) == 2 / 3

def test_consistency_rate_empty_list_is_zero():
    assert consistency_rate([]) == 0.0
