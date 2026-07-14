from app.data.indicators import moving_average, compute_indicators

def test_moving_average_known_values():
    prices = [1, 2, 3, 4, 5]
    result = moving_average(prices, window=3)
    assert result[:2] == [None, None]
    assert result[2] == 2.0
    assert result[3] == 3.0
    assert result[4] == 4.0

def test_compute_indicators_shape():
    price_history = [
        {"close": float(10 + i), "volume": float(1000 + i * 10)} for i in range(30)
    ]
    result = compute_indicators(price_history)
    assert "ma5" in result and "ma20" in result and "rsi14" in result and "macd" in result
    assert len(result["ma5"]) == 30
    assert result["volume_trend"] in ("上升", "平稳/下降")
