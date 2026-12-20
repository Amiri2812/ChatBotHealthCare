from fastapi import APIRouter, Depends, Request, Response

from app.dependencies import require_metrics
from app.schemas import HealthResponse, MetricsResponse

router = APIRouter(prefix="/api", tags=["operations"])


@router.get("/health", response_model=HealthResponse)
def health():
    # Liveness only. Do not load models or disclose configuration.
    return {"status": "ok"}


@router.get("/metrics", response_model=MetricsResponse, dependencies=[Depends(require_metrics)])
def metrics(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return request.app.state.pipeline_service.metrics()
