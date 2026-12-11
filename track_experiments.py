import os
import json
import hashlib
import platform
import subprocess
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
import mlflow
import mlflow.sklearn
import sklearn

from train import train_models
from evaluate import evaluate_model, ACCURACY_THRESHOLD
from validation import predict_label


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5001"
)

EXPERIMENT_NAME = "support-classifier"
MODEL_NAME = "support-classifier"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track_experiments():
    #подключаемся к MLflow
    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    #текущая версию кода
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True
    ).strip()

    #обучаем модели заново 
    train_models()

    results = {}

    for model_name in ["baseline", "candidate"]:
        with mlflow.start_run(run_name=model_name) as run:

            model = joblib.load(f"models/{model_name}.pkl")
            metrics = evaluate_model(model_name)

            vectorizer = model.named_steps["vectorizer"]
            classifier = model.named_steps["classifier"]

            #логируем параметры
            mlflow.log_params({
                "model_type": "LogisticRegression",
                "vectorizer": type(vectorizer).__name__,
                "analyzer": vectorizer.analyzer,
                "ngram_range": str(vectorizer.ngram_range),
                "C": classifier.C,
                "solver": classifier.solver,
                "max_iter": classifier.max_iter,
                "random_state": classifier.random_state,
                "accuracy_threshold": ACCURACY_THRESHOLD,
                "python_version": platform.python_version(),
                "sklearn_version": sklearn.__version__
            })

            #логируем метрики
            mlflow.log_metrics({
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "invalid_rejected": metrics["invalid_rejected"],
                "invalid_total": metrics["invalid_total"],
                "quality_gate_passed": int(metrics["passed"])
            })

            #фиксируем версии кода, данных и признаков
            mlflow.set_tags({
                "git_commit": git_commit,
                "train_version": "v1.0",
                "eval_version": "v1.0",
                "train_hash": file_hash("data/train.csv"),
                "eval_hash": file_hash("eval/eval.csv"),
                "preprocessing_version": model_name,
                "model_version": (
                    "v1" if model_name == "baseline" else "v2"
                ),
                "command": "python track_experiments.py"
            })

            #сохраняем файлы оценки
            for suffix in [
                "predictions",
                "errors",
                "confusion_matrix"
            ]:
                mlflow.log_artifact(
                    f"artifacts/{model_name}_{suffix}.csv",
                    artifact_path="evaluation"
                )

            mlflow.log_dict(metrics, "evaluation/metrics.json")
            mlflow.log_artifact("requirements-lock.txt")

            #сохраняем обученную модель в MLflow
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model"
            )

            text = "Курьер опаздывает"

            start = perf_counter()
            prediction = predict_label(model, text)
            latency_ms = (perf_counter() - start) * 1000

            request_log = {
                "request_id": str(uuid4()),
                "run_id": run.info.run_id,
                "model_version": (
                    "v1" if model_name == "baseline" else "v2"
                ),
                "prediction": str(prediction),
                "latency_ms": round(latency_ms, 3),
                "input_length": len(text),
                "status": "success"
            }

            mlflow.log_dict(
                request_log,
                "logs/example_request.json"
            )

            results[model_name] = {
                "run_id": run.info.run_id,
                "model_uri": f"runs:/{run.info.run_id}/model",
                "metrics": metrics
            }

            print(f"\nRun ID: {run.info.run_id}")

    candidate = results["candidate"]

    if candidate["metrics"]["passed"]:
        registered_model = mlflow.register_model(
            model_uri=candidate["model_uri"],
            name=MODEL_NAME
        )

        candidate["registry_version"] = registered_model.version

        model_uri = (
            f"models:/{MODEL_NAME}/{registered_model.version}"
        )

        loaded_model = mlflow.sklearn.load_model(model_uri)

        prediction = predict_label(
            loaded_model,
            "Курьер опаздывает"
        )

        print("\nМодель успешно зарегистрирована")
        print("Название:", MODEL_NAME)
        print("Версия:", registered_model.version)
        print("Проверочное предсказание:", prediction)

    else:
        print("Выпуск candidate заблокирован")

    #сохраняем идентификаторы экспериментов
    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "experiment_id": experiment.experiment_id,
        "git_commit": git_commit,
        "runs": results
    }

    with open("artifacts/mlflow_runs.json", "w") as file:
        json.dump(summary, file, indent=4)


if __name__ == "__main__":
    track_experiments()