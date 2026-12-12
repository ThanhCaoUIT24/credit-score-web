"""FastAPI application entrypoint for Credit Score Classification."""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.model_service import CreditModelService, ModelNotReadyError
from app.schemas import (
    CreditPredictionRequest,
    CreditPredictionResponse,
    HealthResponse,
    ReadyResponse,
    SchemaMetadataResponse,
)

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", str(BASE_DIR / "artifacts")))
FRONTEND_DIR = BASE_DIR / "frontend"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("credit_score_api")


def create_app(artifact_dir: Path | None = None) -> FastAPI:
    """Create and configure the FastAPI app (supports custom artifact_dir for tests)."""
    service = CreditModelService(artifact_dir or ARTIFACT_DIR)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        service.load()
        fastapi_app.state.model_service = service
        yield

    fastapi_app = FastAPI(
        title="Credit Score Classification API",
        version="1.0.0",
        description="Production inference API powered by CatBoost",
        lifespan=lifespan,
    )
    fastapi_app.state.model_service = service

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @fastapi_app.middleware("http")
    async def log_requests(request: Request, call_next):
        request_id = str(uuid.uuid4())[:8]
        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "req_id=%s method=%s path=%s status=%s latency_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            latency_ms,
        )
        return response

    @fastapi_app.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @fastapi_app.get("/ready", response_model=ReadyResponse, tags=["System"])
    def ready(request: Request) -> ReadyResponse:
        svc: CreditModelService = request.app.state.model_service
        if not svc.is_ready:
            raise HTTPException(
                status_code=503,
                detail=svc.load_error or "Model artifacts not loaded.",
            )
        assert svc.metadata is not None
        return ReadyResponse(
            ready=True,
            model_loaded=True,
            model_version=str(svc.metadata.get("model_version", "1.0.0")),
        )

    @fastapi_app.get(
        "/api/v1/schema",
        response_model=SchemaMetadataResponse,
        tags=["Metadata"],
    )
    def get_schema(request: Request) -> SchemaMetadataResponse:
        svc: CreditModelService = request.app.state.model_service
        try:
            return SchemaMetadataResponse(**svc.get_ui_schema())
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @fastapi_app.get("/api/v1/samples", tags=["Metadata"])
    def get_samples(request: Request) -> list[dict[str, Any]]:
        svc: CreditModelService = request.app.state.model_service
        if not svc.is_ready:
            raise HTTPException(
                status_code=503,
                detail=svc.load_error or "Model artifacts not loaded.",
            )
        return svc.sample_inputs

    @fastapi_app.post(
        "/api/v1/predict",
        response_model=CreditPredictionResponse,
        tags=["Inference"],
    )
    def predict(
        payload: CreditPredictionRequest,
        request: Request,
    ) -> CreditPredictionResponse:
        svc: CreditModelService = request.app.state.model_service
        start = time.perf_counter()
        request_id = str(uuid.uuid4())[:8]
        try:
            result = svc.predict(payload.to_feature_payload())
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("req_id=%s unexpected inference error", request_id)
            raise HTTPException(status_code=500, detail="Internal inference error") from exc

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return CreditPredictionResponse(
            request_id=request_id,
            latency_ms=latency_ms,
            **result,
        )

    if FRONTEND_DIR.exists():
        fastapi_app.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_DIR)),
            name="static",
        )

        @fastapi_app.get("/", include_in_schema=False)
        def serve_frontend() -> FileResponse:
            return FileResponse(str(FRONTEND_DIR / "index.html"))

    return fastapi_app


app = create_app()

