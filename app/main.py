import os
import json
import logging

from pathlib import Path
from time import perf_counter
from uuid import uuid4
from contextlib import asynccontextmanager

import joblib

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, constr

from validation import validate_text, MAX_TEXT_LENGTH


logger = logging.getLogger("uvicorn.error")


#загрузка модели
@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.environ["MODEL_DIR"])

    app.state.model = joblib.load(
        model_dir / "model.pkl"
    )

    app.state.release = json.loads(
        (model_dir / "release.json").read_text(
            encoding="utf-8"
        )
    )

    yield


#приложение
app = FastAPI(
    title="ML Support Classifier",
    description="Классификация обращений службы доставки еды",
    version="1.0.0",
    lifespan=lifespan
)


#схема входных данных
class PredictRequest(BaseModel):
    text: constr(
        strict=True,
        max_length=MAX_TEXT_LENGTH
    )


#схема ответа
class PredictResponse(BaseModel):
    prediction: str
    model_version: str
    request_id: str


#логирование каждого запроса
@app.middleware("http")
async def log_request(request: Request, call_next):
    request.state.request_id = str(uuid4())
    start = perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        response = JSONResponse(
            status_code=500,
            content={"detail": "Внутренняя ошибка сервиса"}
        )

    latency_ms = (perf_counter() - start) * 1000

    log = {
        "request_id": request.state.request_id,
        "model_version": str(
            app.state.release["registry_version"]
        ),
        "method": request.method,
        "endpoint": (
            request.url.path
            if request.url.path in [
                "/predict", "/health", "/version"
            ]
            else "other"
        ),
        "status_code": response.status_code,
        "latency_ms": round(latency_ms, 3),
        "input_length": getattr(
            request.state, "input_length", None
        ),
        "inference_ms": getattr(
            request.state, "inference_ms", None
        ),
        "prediction": getattr(
            request.state, "prediction", None
        )
    }

    logger.info(json.dumps(log, ensure_ascii=False))

    response.headers["X-Request-ID"] = (
        request.state.request_id
    )

    return response


#обработка ошибок 
@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Некорректный формат или длина текста",
            "request_id": request.state.request_id
        }
    )


#проверка работоспособности сервиса
@app.get("/health")
def health():
    return {"status": "ok"}


#информация о версии модели
@app.get("/version")
def version():
    release = app.state.release

    return {
        "model": release["model"],
        "registered_model": release["registered_model"],
        "model_version": str(release["registry_version"]),
        "run_id": release["run_id"],
        "git_commit": release["git_commit"]
    }


#получение предсказания
@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request):
    request.state.input_length = len(payload.text)

    #проверка входных данных
    try:
        text = validate_text(payload.text)
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    #предсказание модели
    start = perf_counter()

    prediction = str(
        app.state.model.predict([text])[0]
    )

    request.state.inference_ms = round(
        (perf_counter() - start) * 1000,
        3
    )

    request.state.prediction = prediction

    return {
        "prediction": prediction,
        "model_version": str(
            app.state.release["registry_version"]
        ),
        "request_id": request.state.request_id
    }