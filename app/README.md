# FastAPI backend

Run from the repository root with Python 3.11 and the project virtual environment.

```powershell
python -m pip install fastapi "pydantic>=2,<3" "uvicorn[standard]" httpx PyYAML python-dotenv
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Swagger is available at http://127.0.0.1:8000/docs. Health is a liveness
check and does not load models. Real chat requires the NLP implementation,
a calibrated RAG index and a configured local LLM. The default pipeline
blocks free-form requests to external Gemini. See the previous steps for
local llama.cpp/Ollama configuration. Use fictional data for demonstrations.

## Routes

| Method | Path | Access |
|---|---|---|
| POST | /api/sessions | Creates a session and returns its secret token |
| POST | /api/chat | X-Session-Token header and session_id in JSON |
| GET | /api/history/{session_id} | X-Session-Token header |
| DELETE | /api/history/{session_id} | X-Session-Token header |
| GET | /api/health | Public liveness |
| GET | /api/metrics | Authorization Bearer token, if configured |

Create a session with JSON `{"remember": false}` (the default). Set
`remember` to true only after explicit consent to store conversation text
in process memory. Deleting history also revokes that consent. Sessions
expire after 30 minutes and do not survive a restart. The token is returned
only at creation. Keep it private and send it in the header for chat and
history requests. A session ID alone grants no access.

Chat JSON contains `message`, `session_id` and optional `language`
(`fr`, `en` or `ar`). Without a language, the pipeline detects it.
The response contains `session_id`, `answer`, `language`, `intent`,
`sources`, `status`, `model` and `response_time_ms`. Statuses are
`answered`, `emergency`, `insufficient_evidence`, `out_of_scope` and
`error`. A pipeline error is exposed as HTTP 503. Invalid input returns
422 and invalid session credentials return 401.

## PowerShell smoke test

With the server running in another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
$session = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/sessions -ContentType "application/json" -Body '{"remember":false}'
$headers = @{ "X-Session-Token" = $session.session_token }
$body = @{ session_id = $session.session_id; message = "Information générale sur le diabète"; language = "fr" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/chat -Headers $headers -ContentType "application/json; charset=utf-8" -Body ([System.Text.Encoding]::UTF8.GetBytes($body))
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/history/$($session.session_id)" -Headers $headers
```

Chat may return 503 until NLP, RAG and the local model are ready.
History is empty when `remember` is false.

## Operations and privacy

Metrics are disabled until `CHAT_METRICS_TOKEN` is set in the server's
environment to a random secret of at least 32 characters. Send it as
`Authorization: Bearer <token>`. Metrics contain aggregate counts and
latency only. For a local PowerShell server, generate a token before starting:

```powershell
$bytes = New-Object byte[] 32
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($bytes)
$rng.Dispose()
$env:CHAT_METRICS_TOKEN = [Convert]::ToBase64String($bytes)
```

Optional `CHAT_ALLOWED_ORIGINS` is a comma-separated list of exact browser
origins. CORS is disabled by default. Set it to the frontend's actual origin
when needed. Never use a wildcard.

This is a single-worker academic prototype. Session tokens are capabilities,
not user accounts. Use one worker for the in-memory store. Before deployment,
arrange TLS, rate limits, authenticated user access and a shared protected
session store if multiple workers are needed. Avoid real patient data in
demonstrations. Do not log message bodies or session tokens.

## Tests

```powershell
python -m unittest discover -s tests/integration -p "test_api.py" -v
```

API tests use fictional dependencies and do not call a real LLM.
