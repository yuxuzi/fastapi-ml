"""The FastAPI app. The model loads once, in the lifespan, before the first request."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .dataset import LABEL_NAMES
from .model import ModelBundle, load_bundle, predict
from .schemas import HealthResponse, ModelInfoResponse, PredictRequest, PredictResponse
from .settings import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Return the app. Tests pass ``settings`` with a temporary model path."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Loading here means a missing or unreadable model stops the service at start-up.
        app.state.bundle = load_bundle(settings.model_path)
        yield

    app = FastAPI(title=settings.title, version="1.0.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Return 422 without echoing the rejected input: FastAPI's default echo fails on inf."""
        errors = [
            {key: value for key, value in error.items() if key != "input"} for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report that the service is up."""
        return HealthResponse(status="ok")

    @app.get("/model-info", response_model=ModelInfoResponse)
    def model_info(request: Request) -> ModelInfoResponse:
        """Describe the loaded model: its features, labels, training date, and accuracy."""
        bundle: ModelBundle = request.app.state.bundle
        return ModelInfoResponse(
            model_type=type(bundle.estimator).__name__,
            model_version=bundle.version,
            feature_names=list(bundle.feature_names),
            label_names=list(LABEL_NAMES),
            trained_at=bundle.trained_at,
            train_rows=bundle.train_rows,
            accuracy=bundle.accuracy,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict_label(body: PredictRequest, request: Request) -> PredictResponse:
        """Score one row of readings. A plain ``def`` runs in FastAPI's threadpool."""
        bundle: ModelBundle = request.app.state.bundle
        label, probability = predict(bundle, body.features)
        return PredictResponse(label=label, probability=probability, model_version=bundle.version)

    return app
