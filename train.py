import pandas as pd
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def train_models():
    #загрузка данных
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

    #улучшенная версия 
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

    #обучаем обе модели
    baseline.fit(X_train, y_train)
    candidate.fit(X_train, y_train)

    #папка для сохранения моделей
    Path("models").mkdir(exist_ok=True)

    #сохраняем обученные модели
    joblib.dump(baseline, "models/baseline.pkl")
    joblib.dump(candidate, "models/candidate.pkl")

    print("Baseline сохранен в models/baseline.pkl")
    print("Candidate сохранен в models/candidate.pkl")


if __name__ == "__main__":
    train_models()