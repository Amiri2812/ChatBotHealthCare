from fastapi import APIRouter, Header, HTTPException, Request

from app.dependencies import require_session
from app.schemas import ChatRequest, ChatResponse
from src.chatbot.pipeline import guess_language
from src.chatbot.safety import assess_safety

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request,
         x_session_token: str | None = Header(default=None)):
    require_session(request, body.session_id, x_session_token)
    try:
        pipeline = request.app.state.pipeline_service.get()
        result = pipeline.generate(body.message, body.session_id, preferred_language=body.language)
    except Exception:
        # Keep urgent guidance available if configuration or initialization fails.
        language = body.language or guess_language(body.message)
        decision = assess_safety(body.message, language)
        if decision.action in ("emergency", "clarify"):
            return {"session_id": body.session_id, "answer": decision.message, "language": language,
                    "intent": "emergency" if decision.action == "emergency" else "unknown",
                    "sources": [], "status": "emergency" if decision.action == "emergency"
                    else "insufficient_evidence", "model": None, "response_time_ms": 0.0}
        raise HTTPException(status_code=503, detail="Chat service unavailable") from None
    if result.get("status") == "error":
        raise HTTPException(status_code=503, detail="Chat service unavailable")
    return result
