MAX_TEXT_LENGTH = 1000


def validate_text(text):
    if not isinstance(text, str):
        raise ValueError("Текст должен быть строкой")

    text = text.strip()

    if not text:
        raise ValueError("Текст не должен быть пустым")

    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError("Текст слишком длинный")

    if not any(char.isalpha() for char in text):
        raise ValueError("Текст должен содержать буквы")

    return text


def predict_label(model, text):
    text = validate_text(text)
    return model.predict([text])[0]