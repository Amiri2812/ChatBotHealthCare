from unittest.mock import Mock, patch

import pytest

from frontend import api_client

SESSION = {"session_id": "abc", "session_token": "secret"}


def test_send_message_uses_token_and_omits_auto_language():
    response = Mock(ok=True)
    response.json.return_value = {"answer": "ok"}
    with patch.object(api_client.requests, "request", return_value=response) as request:
        assert api_client.send_message(SESSION, "Question") == {"answer": "ok"}
    kwargs = request.call_args.kwargs
    assert kwargs["headers"] == {"X-Session-Token": "secret"}
    assert kwargs["json"] == {"message": "Question", "session_id": "abc"}


@pytest.mark.parametrize("status,code", [(401, "session"), (422, "invalid"), (503, "unavailable")])
def test_http_errors(status, code):
    response = Mock(ok=False, status_code=status)
    with patch.object(api_client.requests, "request", return_value=response):
        with pytest.raises(api_client.ApiError) as error:
            api_client.create_session()
    assert error.value.code == code
