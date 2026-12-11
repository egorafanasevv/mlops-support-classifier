import joblib

baseline = joblib.load("models/baseline.pkl")
candidate = joblib.load("models/candidate.pkl")

texts = [
    "Курьер опаздывает",
    "С карты списали деньги",
    "В заказе не хватает бургера"
]

for text in texts:
    print("Обращение:", text)
    print("Baseline:", baseline.predict([text])[0])
    print("Candidate:", candidate.predict([text])[0])
    print()