from src.monitoring.metrics import summarize


def test_summarize_rates():
    result = summarize({"requests": 4, "mean_response_time_ms": 12.0,
                        "by_status": {"answered": 1, "error": 1,
                                      "insufficient_evidence": 1, "emergency": 1}})
    assert result["error_rate"] == 25.0
    assert result["abstention_rate"] == 25.0
    assert result["emergencies"] == 1


def test_summarize_empty():
    assert summarize({"requests": 0, "by_status": {}})["error_rate"] == 0.0
