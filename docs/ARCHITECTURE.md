# Conversation pipeline

## Scope

The backend provides general medical information. It does not diagnose or
prescribe. Safety rules and citation checks are limited prototypes and need
multilingual human review before any real-world use.

## Request flow

1. Validate the message and session ID.
2. Screen the original text for potential urgency before calling dependencies.
3. Analyze the text with `src.nlp.pipeline.analyze_text` and repeat safety routing.
4. Route greetings, out-of-scope requests and uncertain intents when possible.
5. Retrieve validated passages with `src.rag.retriever.retrieve`.
6. Build a bounded prompt with separate system and user messages.
7. Generate locally or through the explicitly permitted evaluation path.
8. Check the answer and cited chunk IDs, then return the structured response.
9. Record aggregate status counts and latency in process memory.

`src.chatbot.pipeline.generate_response(message, session_id)` returns the
`ChatResponse` fields from `src.common.schemas`. Dependency failures return
`error`, while a successful retrieval with no evidence returns
`insufficient_evidence`. Safety can return `emergency` without consulting
NLP, retrieval or the LLM. The language guess used for early replies is
heuristic. The NLP language is used after a successful analysis.

## Privacy and providers

The default pipeline never sends a free-form question to Gemini. External
experiments require `ALLOW_EXTERNAL_LLM=true` and an explicit, reviewed
`fictional_questions` allowlist passed to a separate
`ConversationPipeline` instance. Use only fictional, non-identifying questions
and reviewed non-identifying source passages. Never populate the allowlist
from live user input. Stored history is excluded from external prompts.

Memory is disabled by default. If enabled for local development, it is
in-process and requires authorization at the API boundary. Session IDs alone
do not authenticate callers. Aggregate metrics contain no message text or
session IDs and reset on process restart.

## Dependencies and coordination

The NLP team must provide `analyze_text(text: str) -> dict` with the language,
intent, confidence and entities described in `docs/CONTRACT.md`. If unavailable
or invalid, the pipeline returns `error`. The RAG team must provide
`retrieve(query: str, language: str, top_k: int = 5) -> list[dict]` and a
compatible calibrated index. Retrieval errors return `error`. No matches return
`insufficient_evidence`. See the shared contract for metadata.

The offline demonstration uses fictional doubles in `tests/fixtures` only.
Run from the repository root.

```powershell
python -m tests.fixtures.demo_pipeline
python -m unittest discover -s tests/chatbot -p "test_*.py" -v
```

Citation membership does not establish that a claim is supported or medically
correct. Language consistency and detailed safety validation require further
work and evaluation.
