"""Session and metrics authorization."""
import hashlib
import hmac

from fastapi import Header, HTTPException, Request, status


def require_session(request: Request, session_id: str, token: str | None):
    if not request.app.state.sessions.authorized(session_id, token):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid session credentials")


def require_metrics(request: Request, authorization: str | None = Header(default=None)):
    expected = request.app.state.metrics_token
    if not expected or len(expected) < 32:
        raise HTTPException(status_code=503, detail="Metrics are disabled")
    scheme, _, supplied = (authorization or "").partition(" ")
    digest = lambda s: hashlib.sha256(s.encode("utf-8")).digest()
    if scheme.lower() != "bearer" or not supplied or len(supplied) > 256 or not hmac.compare_digest(
        digest(expected), digest(supplied)
    ):
        raise HTTPException(status_code=401, detail="Invalid metrics credentials",
                            headers={"WWW-Authenticate": "Bearer"})
