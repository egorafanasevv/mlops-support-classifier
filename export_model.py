import argparse
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

from quality_gate import passes_gate


def export_model(release_path):
    #информация о выпуске модели
    release = json.loads(
        Path(release_path).read_text(encoding="utf-8")
    )

    metrics = release["metrics"]

    #проверяем качество модели
    if not passes_gate(
        metrics["accuracy"],
        metrics["invalid_rejected"],
        metrics["invalid_total"]
    ):
        raise ValueError("Модель не прошла quality gate")

    #MLflow
    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5001"
        )
    )

    version = release["registry_version"]
    model_uri = release["model_uri"]

    #проверяем связь версии модели с экспериментом
    client = mlflow.MlflowClient()

    registered = client.get_model_version(
        release["registered_model"],
        version
    )

    if registered.run_id != release["run_id"]:
        raise ValueError("Run ID модели не совпадает")

    #загружаем модель
    model = mlflow.sklearn.load_model(model_uri)

    #отдельная папка для версии модели
    model_dir = Path("models/releases") / f"v{version}"
    model_dir.mkdir(parents=True, exist_ok=True)

    #сохраняем модель 
    joblib.dump(model, model_dir / "model.pkl")

    (model_dir / "release.json").write_text(
        json.dumps(release, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("Модель успешно выгружена")
    print("Версия:", version)
    print("Run ID:", release["run_id"])
    print("Папка:", model_dir)

    #проверяем предсказание
    print(
        "Предсказание:",
        model.predict(["Курьер опаздывает"])[0]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("release_path")
    args = parser.parse_args()

    export_model(args.release_path)