import json
from pathlib import Path
from statistics import mean


def analyze_logs():
    requests = []

    #логи сервиса
    with open("logs/monitoring.log", encoding="utf-8") as file:
        for line in file:
            start = line.find("{")

            if start == -1:
                continue

            try:
                record = json.loads(line[start:])
            except json.JSONDecodeError:
                continue

            if record.get("endpoint") == "/predict":
                requests.append(record)

    total = len(requests)

    if total == 0:
        raise SystemExit("В логах нет запросов к модели")

    #количество запросов разных типов
    successful = sum(
        200 <= r["status_code"] < 300
        for r in requests
    )

    invalid = sum(
        400 <= r["status_code"] < 500
        for r in requests
    )

    server_errors = sum(
        r["status_code"] >= 500
        for r in requests
    )

    #время выполнения запросов
    latencies = [
        r["latency_ms"] for r in requests
    ]

    inference_times = [
        r["inference_ms"]
        for r in requests
        if r["inference_ms"] is not None
    ]

    #формируем отчет
    report = {
        "model_versions": sorted({
            r["model_version"] for r in requests
        }),
        "total_requests": total,
        "successful_requests": successful,
        "invalid_requests": invalid,
        "server_errors": server_errors,
        "error_rate": round(
            (invalid + server_errors) / total, 4
        ),
        "server_error_rate": round(
            server_errors / total, 4
        ),
        "mean_latency_ms": round(mean(latencies), 3),
        "max_latency_ms": round(max(latencies), 3),
        "mean_inference_ms": (
            round(mean(inference_times), 3)
            if inference_times else None
        )
    }

    print(json.dumps(report, indent=4))

    #результаты мониторинга
    Path("artifacts/monitoring").mkdir(
        parents=True, exist_ok=True
    )

    with open(
        "artifacts/monitoring/metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)


if __name__ == "__main__":
    analyze_logs()