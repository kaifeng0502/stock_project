from eval.provenance import check_provenance


def test_check_provenance_flags_hallucinated_number():
    report_text = "该股票PE为15.3倍，预计明年增速达到99.9%。"
    source_fields = {"pe": "15.3", "roe": "0.18"}
    result = check_provenance(report_text, source_fields)
    assert "99.9%" in result["ungrounded"]
    assert "15.3" not in result["ungrounded"]
    assert result["total"] == 2
    assert result["grounded"] == 1


def test_check_provenance_no_numbers_returns_none_rate():
    result = check_provenance("整体估值合理，无明显风险。", {"pe": "15.3"})
    assert result["total"] == 0
    assert result["rate"] is None
