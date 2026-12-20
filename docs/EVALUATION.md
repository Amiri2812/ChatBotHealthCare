# Evaluation

## Response validation

The offline test suite checks exact citation IDs against the passages actually
included in the prompt. It rejects missing or malformed citations, unknown IDs,
links generated in the answer, empty output and selected unsafe patterns.
Explicit personalized requests are routed before generation. The pipeline
also checks the estimated answer language against the NLP language.

Language detection uses script and common words. Short or mixed-language
answers may be rejected as uncertain. The safety patterns are incomplete and
can produce false positives or miss unsafe statements. A rejected generated
answer is withheld and the pipeline returns an error response.

Citation membership does not establish that a passage supports a claim or
that the medical information is correct. Evaluate factual support, safety and
language with qualified human reviewers and independent multilingual cases.
Do not use this prototype for clinical decisions.

Run from the repository root.

```powershell
python -m unittest discover -s tests/chatbot -p "test_*.py" -v
```

These tests use fictional data and do not call a real LLM.
