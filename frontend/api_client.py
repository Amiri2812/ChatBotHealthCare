"""Client HTTP du backend FastAPI (voir app/schemas.py)."""
import os

import requests

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiError(Exception):
    """code : unreachable, timeout, session, invalid ou unavailable."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _request(method, path, token=None, timeout=10, **kwargs):
    headers = {"X-Session-Token": token} if token else {}
    try:
        response = requests.request(method, BACKEND_URL + path, headers=headers,
                                    timeout=timeout, **kwargs)
    except requests.Timeout:
        raise ApiError("timeout") from None
    except requests.RequestException:
        raise ApiError("unreachable") from None
    if not response.ok:
        codes = {401: "session", 422: "invalid"}
        raise ApiError(codes.get(response.status_code, "unavailable"))
    return response.json()


def create_session(remember=False):
    return _request("POST", "/api/sessions", json={"remember": remember})


def send_message(session, message, language=None):
    body = {"message": message, "session_id": session["session_id"]}
    if language:
        body["language"] = language
    # Le LLM local peut mettre jusqu'à 300 s à répondre.
    return _request("POST", "/api/chat", token=session["session_token"],
                    json=body, timeout=310)


def delete_history(session):
    _request("DELETE", f"/api/history/{session['session_id']}",
             token=session["session_token"])
