from app.data.indicators import moving_average, compute_indicators, rsi

def test_rsi_all_gains_is_100():
    # Monotonically increasing prices: at least 15 values so the window=14
    # rolling average is fully populated with only gains (no losses).
    prices = [float(i) for i in range(1, 16)]
    result = rsi(prices, window=14)
    assert result[:14] == [None] * 14
    assert result[14] == 100.0

def test_rsi_no_movement_is_50():
    # Flat price series: no gains and no losses across the full window.
    prices = [10.0] * 15
    result = rsi(prices, window=14)
    assert result[:14] == [None] * 14
    assert result[14] == 50.0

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
