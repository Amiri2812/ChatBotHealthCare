"""FastAPI entry point. Run one worker for the in-memory session store."""
import asyncio
from contextlib import asynccontextmanager, suppress
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.database import SessionStore
from app.routes import chat, health, history
from app.services import PipelineService
from src.chatbot.pipeline import ConversationPipeline


def create_app(*, sessions=None, pipeline_factory=ConversationPipeline, metrics_token=None,
               allowed_origins=None):
    store = sessions if sessions is not None else SessionStore()

    @asynccontextmanager
    async def lifespan(application):
        async def expire_sessions():
            while True:
                await asyncio.sleep(60)
                store.cleanup()
        task = asyncio.create_task(expire_sessions())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    application = FastAPI(title="ChatBotHealthCare", version="0.1.0", lifespan=lifespan,
                          description="Academic medical information assistant.")
    application.state.sessions = store
    application.state.pipeline_service = PipelineService(store, pipeline_factory)
    application.state.metrics_token = (
        os.environ.get("CHAT_METRICS_TOKEN", "") if metrics_token is None else metrics_token
    )
    if allowed_origins is None:
        allowed_origins = [s.strip() for s in os.environ.get("CHAT_ALLOWED_ORIGINS", "").split(",") if s.strip()]
    if "*" in allowed_origins:
        raise ValueError("Wildcard CORS origins are not allowed")
    if allowed_origins:
        application.add_middleware(CORSMiddleware, allow_origins=allowed_origins,
            allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type", "X-Session-Token", "Authorization"])

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # FastAPI's default validation details may echo medical input.
        return JSONResponse(status_code=422, content={"detail": "Invalid request"},
                            headers={"Cache-Control": "no-store"})

    @application.exception_handler(ResponseValidationError)
    async def invalid_response(request: Request, exc: ResponseValidationError):
        return JSONResponse(status_code=500, content={"detail": "Invalid service response"},
                            headers={"Cache-Control": "no-store"})

    @application.middleware("http")
    async def no_cache_chat(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith(("/api/chat", "/api/sessions", "/api/history", "/api/metrics")):
            response.headers["Cache-Control"] = "no-store"
        return response

    application.include_router(chat.router)
    application.include_router(history.router)
    application.include_router(health.router)
    return application


app = create_app()
