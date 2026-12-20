from fastapi import APIRouter, Header, HTTPException, Request, Response

from app.database import SessionCapacityError
from app.schemas import HistoryResponse, SessionRequest, SessionResponse

router = APIRouter(prefix="/api", tags=["sessions"])


@router.post("/sessions", response_model=SessionResponse, status_code=201)
def create_session(body: SessionRequest, request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return request.app.state.sessions.create(remember=body.remember)
    except SessionCapacityError:
        raise HTTPException(status_code=503, detail="Session capacity reached") from None


@router.get("/history/{session_id}", response_model=HistoryResponse)
def get_history(session_id: str, request: Request, response: Response,
                x_session_token: str | None = Header(default=None)):
    result = request.app.state.sessions.history(session_id, x_session_token)
    if result is None:
        raise HTTPException(status_code=401, detail="Invalid session credentials")
    response.headers["Cache-Control"] = "no-store"
    return result


@router.delete("/history/{session_id}", status_code=204)
def delete_history(session_id: str, request: Request,
                   x_session_token: str | None = Header(default=None)):
    if not request.app.state.sessions.clear_history(session_id, x_session_token):
        raise HTTPException(status_code=401, detail="Invalid session credentials")
    return Response(status_code=204, headers={"Cache-Control": "no-store"})
