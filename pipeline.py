import argparse
import json
import re
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn

from train import train_models
from quality_gate import passes_gate
from validation import predict_label
from track_experiments import (
    track_experiments,
    file_hash,
    TRACKING_URI,
    MODEL_NAME
)


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )


def read_json(path):
    if not path.exists():
        raise SystemExit(f"Не найден необходимый файл: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def source_info():
    return {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True
        ).strip(),
        "train_hash": file_hash("data/train.csv"),
        "eval_hash": file_hash("eval/eval.csv"),
        "requirements_hash": file_hash("requirements-lock.txt")
    }


def check_prepared(run_dir):
    prepared = read_json(run_dir / "prepared.json")

    if prepared != source_info():
        raise SystemExit(
            "Код, данные или зависимости изменились. "
            "Используйте новый run-id."
        )


def prepare(run_dir):
    print("\n===== PREPARE =====")

    run_dir.mkdir(parents=True, exist_ok=True)

    if (run_dir / "prepared.json").exists():
        check_prepared(run_dir)
        print("Модели уже подготовлены")
        return

    train_models(run_dir / "models")

    save_json(run_dir / "prepared.json", source_info())

    print("PREPARE: SUCCESS")


def evaluate(run_dir):
    print("\n===== EVALUATE =====")

    check_prepared(run_dir)

    if (run_dir / "mlflow_runs.json").exists():
        print("Результаты оценки уже существуют")
        return

    track_experiments(
        model_dir=run_dir / "models",
        artifacts_dir=run_dir,
        train=False
    )

    print("EVALUATE: SUCCESS")


def validate(run_dir, model_name):
    print("\n===== VALIDATE =====")

    check_prepared(run_dir)

    summary = read_json(run_dir / "mlflow_runs.json")
    result = summary["runs"][model_name]
    metrics = result["metrics"]

    passed = passes_gate(
        metrics["accuracy"],
        metrics["invalid_rejected"],
        metrics["invalid_total"]
    )

    save_json(run_dir / "validation.json", {
        "model": model_name,
        "run_id": result["run_id"],
        "accuracy": metrics["accuracy"],
        "passed": passed
    })

    print(f"Модель: {model_name}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")

    if not passed:
        print("Quality gate: FAILED")
        print("Выпуск модели заблокирован")
        raise SystemExit(1)

    print("Quality gate: PASSED")
    print("VALIDATE: SUCCESS")


def publish(run_dir, model_name):
    print("\n===== PUBLISH =====")

    check_prepared(run_dir)

    validation = read_json(run_dir / "validation.json")
    summary = read_json(run_dir / "mlflow_runs.json")

    result = summary["runs"][model_name]
    metrics = result["metrics"]

    # Повторно проверяем разрешение на выпуск
    if (
        not validation["passed"]
        or validation["model"] != model_name
        or validation["run_id"] != result["run_id"]
        or not passes_gate(
            metrics["accuracy"],
            metrics["invalid_rejected"],
            metrics["invalid_total"]
        )
    ):
        raise SystemExit("Выпуск модели запрещен")

    if (run_dir / "release.json").exists():
        print("Модель уже зарегистрирована")
        return

    mlflow.set_tracking_uri(TRACKING_URI)

    #регистрируем модель в MLflow
    registered = mlflow.register_model(
        model_uri=result["model_uri"],
        name=MODEL_NAME
    )

    registry_uri = f"models:/{MODEL_NAME}/{registered.version}"

    #проверяем загрузку модели
    model = mlflow.sklearn.load_model(registry_uri)

    prediction = predict_label(
        model,
        "Курьер опаздывает"
    )

    if prediction != "delivery":
        raise SystemExit("Проверочное предсказание не прошло")

    #сохраняем информацию о выпуске
    release = {
        "model": model_name,
        "registered_model": MODEL_NAME,
        "registry_version": str(registered.version),
        "model_uri": registry_uri,
        "run_id": result["run_id"],
        "git_commit": summary["git_commit"],
        "metrics": metrics,
        "smoke_test": str(prediction)
    }

    save_json(run_dir / "release.json", release)

    print(f"Модель: {MODEL_NAME}")
    print(f"Версия: {registered.version}")
    print(f"Проверочное предсказание: {prediction}")
    print("PUBLISH: SUCCESS")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "step",
        choices=["prepare", "evaluate", "validate", "publish", "all"]
    )

    parser.add_argument(
        "--model",
        choices=["baseline", "candidate"],
        required=True
    )

    parser.add_argument("--run-id", required=True)

    args = parser.parse_args()

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id):
        raise SystemExit("Некорректный run-id")

    run_dir = Path("pipeline_runs") / args.model / args.run_id

    if args.step in ["prepare", "all"]:
        prepare(run_dir)

    if args.step in ["evaluate", "all"]:
        evaluate(run_dir)

    if args.step in ["validate", "all"]:
        validate(run_dir, args.model)

    if args.step in ["publish", "all"]:
        publish(run_dir, args.model)


if __name__ == "__main__":
    main()