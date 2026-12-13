FROM python:3.11-slim

WORKDIR /app

#библиотеки
COPY requirements-docker.txt .

ARG PIP_INDEX_URL=https://pypi.org/simple

RUN pip install --no-cache-dir \
    --timeout 120 \
    --index-url "$PIP_INDEX_URL" \
    -r requirements-docker.txt


COPY app/ ./app/
COPY validation.py .

#копируем выбранную версию модели
ARG MODEL_VERSION=v3

COPY models/releases/${MODEL_VERSION}/ ./model/

#путь к модели
ENV MODEL_DIR=/app/model

#порт приложения
EXPOSE 8000

#FastAPI
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]