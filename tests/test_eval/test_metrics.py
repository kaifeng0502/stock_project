from eval.metrics import hit_rate, brier_score, calibration_buckets, consistency_rate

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

def test_calibration_buckets_confidence_0_7_lands_in_correct_bucket():
    # Regression test for floating-point bucket misassignment: 0.7 / 0.1 ==
    # 6.999999999999999 in Python, so a naive int() truncation would put
    # confidence=0.7 into the "0.6-0.7" bucket instead of "0.7-0.8".
    rows = [{"action": "买入", "confidence": 0.7, "alpha_t20": 0.05} for _ in range(30)]
    buckets = calibration_buckets(rows, "t20")
    assert "0.7-0.8" in buckets
    assert "0.6-0.7" not in buckets
    assert buckets["0.7-0.8"] == 1.0

def test_hit_rate_sell_with_zero_alpha_is_never_a_hit():
    # Regression test: alpha == 0 must not count as a hit for 卖出 (sell)
    # actions. The old expression (alpha > 0) == (action == "买入") evaluated
    # to (0 > 0) == False -> True for sell rows with alpha == 0, incorrectly
    # counting them as hits.
    rows = [{"action": "卖出", "confidence": 0.6, "alpha_t20": 0.0} for _ in range(30)]
    assert hit_rate(rows, "t20") == 0.0
