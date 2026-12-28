"""Indicateurs calculés à partir de la réponse de /api/metrics."""


def summarize(data: dict) -> dict:
    total = data.get("requests", 0)
    statuses = data.get("by_status", {})

    def rate(*names):
        return 100 * sum(statuses.get(n, 0) for n in names) / total if total else 0.0

    return {
        "requests": total,
        "latency_ms": data.get("mean_response_time_ms", 0.0),
        "error_rate": rate("error"),
        "abstention_rate": rate("insufficient_evidence", "out_of_scope"),
        "emergencies": statuses.get("emergency", 0),
        "by_status": statuses,
    }
