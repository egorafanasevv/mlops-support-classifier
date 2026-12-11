import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from validation import validate_text


ACCURACY_THRESHOLD = 0.8
LABELS = ["delivery", "payment", "order"]


def evaluate_model(model_name):
    #загружаем модель и проверочные данные
    model = joblib.load(f"models/{model_name}.pkl")
    df = pd.read_csv("eval/eval.csv", keep_default_na=False)

    predictions = []

    #получаем предсказание для каждого обращения
    for text in df["text"]:
        try:
            text = validate_text(text)
        except ValueError:
            prediction = "invalid"
        else:
            prediction = model.predict([text])[0]

        predictions.append(prediction)

    df["prediction"] = predictions
    df["correct"] = df["expected_label"] == df["prediction"]

    #валидные и невалидные обращения
    valid = df[df["category"] != "invalid"]
    invalid = df[df["category"] == "invalid"]

    #метрики качества
    accuracy = accuracy_score(
        valid["expected_label"],
        valid["prediction"]
    )

    f1 = f1_score(
        valid["expected_label"],
        valid["prediction"],
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    #обработка невалидных запросов
    invalid_rejected = int(
        (invalid["prediction"] == "invalid").sum()
    )

    invalid_total = len(invalid)

    passed = (
        accuracy >= ACCURACY_THRESHOLD
        and invalid_total > 0
        and invalid_rejected == invalid_total
    )

    #матрица ошибок
    matrix = confusion_matrix(
        valid["expected_label"],
        valid["prediction"],
        labels=LABELS
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS
    )

    #неправильные предсказания
    errors = df[~df["correct"]]

    #папка для результатов оценки
    Path("artifacts").mkdir(exist_ok=True)

    #сохраняем результаты в файлы
    df.to_csv(
        f"artifacts/{model_name}_predictions.csv",
        index=False
    )

    errors.to_csv(
        f"artifacts/{model_name}_errors.csv",
        index=False
    )

    matrix_df.to_csv(
        f"artifacts/{model_name}_confusion_matrix.csv"
    )

    print(f"\n===== {model_name.upper()} =====")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-macro: {f1:.4f}")
    print(f"Правильных прогнозов: {valid['correct'].sum()} из {len(valid)}")
    print(f"Отклонено невалидных: {invalid_rejected} из {invalid_total}")

    print("\nМатрица ошибок:")
    print(matrix_df)

    print("\nОшибочные предсказания:")
    print(errors[[
        "id", "text", "expected_label", "prediction"
    ]].to_string(index=False))

    print("\nQuality gate:", "PASSED" if passed else "FAILED")

    #возвращаем метрики 
    return {
        "accuracy": float(accuracy),
        "f1_macro": float(f1),
        "invalid_rejected": invalid_rejected,
        "invalid_total": invalid_total,
        "passed": bool(passed)
    }


if __name__ == "__main__":
    results = {
        "baseline": evaluate_model("baseline"),
        "candidate": evaluate_model("candidate")
    }

    with open("artifacts/metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nРезультаты сохранены в artifacts/metrics.json")