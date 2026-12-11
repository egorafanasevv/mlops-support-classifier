import pandas as pd
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def train_models(model_dir="models"):
    #загружаем обучающие данные
    df = pd.read_csv("data/train.csv")

    X_train = df["text"]
    y_train = df["label"]

    print("Количество обучающих примеров:", len(df))
    print("Распределение классов:")
    print(y_train.value_counts())

    #базовая модель
    baseline = Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", LogisticRegression(
            max_iter=300,
            random_state=42
        ))
    ])

    #улучшенная модель
    candidate = Pipeline([
        ("vectorizer", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5)
        )),
        ("classifier", LogisticRegression(
            max_iter=300,
            random_state=42
        ))
    ])

    #обучаем модели
    baseline.fit(X_train, y_train)
    candidate.fit(X_train, y_train)

    #создаем папку 
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    #сохраняем модели
    joblib.dump(baseline, model_dir / "baseline.pkl")
    joblib.dump(candidate, model_dir / "candidate.pkl")

    print(f"Baseline сохранен в {model_dir / 'baseline.pkl'}")
    print(f"Candidate сохранен в {model_dir / 'candidate.pkl'}")


if __name__ == "__main__":
    train_models()