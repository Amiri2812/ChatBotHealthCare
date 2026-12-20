# NLP integration boundary

`src.chatbot.nlp_adapter.analyze_question(text)` resolves
`src.nlp.pipeline.analyze_text(text)` at call time. The NLP module was
empty at the time of this change. The adapter raises `NLPUnavailableError`
when the function is missing or fails, and `NLPContractError` for invalid
results. No simulated prediction is used in production.

The adapter expects language (`fr`, `en`, `ar`), intent, confidence
(`intent_confidence` or `confidence`) and an entities list. Entity offsets
must refer to the original Python string with an exclusive end. Optional
original and normalized text are checked or filled from the input.
The returned dictionary exposes both confidence field names. Below the
proposed threshold of 0.6 the intent becomes `unknown`. The confidence
still represents the original prediction. Confirm the threshold and label
vocabulary with the NLP team using validation data.

Safety screening must run on the original text before this call and again
with the result. A future pipeline must handle dependency errors explicitly
and preserve urgent routing when NLP is unavailable. Do not log user text.

Tests inject the fictional `tests/fixtures/mock_services.py` analyzer.
Run from the repository root:

    python -m unittest discover -s tests/chatbot -p "test_nlp_adapter.py" -v

## Message for the NLP team

Doha and Maroua, please publish `src/nlp/pipeline.py` with
`analyze_text(text: str) -> dict`. Please confirm the intent and entity
labels, the confidence field and range, and unknown-language behaviour.
Return original-text entity offsets with an exclusive end. Our backend
adapter accepts `intent_confidence` or `confidence` and validates the
result. Please notify us once the implementation and tests are on main.
