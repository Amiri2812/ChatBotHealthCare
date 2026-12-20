# Medical prompt design

Version: `medical-rag-v1`.

`src.llm.prompts.build_prompts` returns a `PromptMessages` object with
`system_prompt`, `user_prompt`, `source_ids` and `version`.
The system prompt contains the medical safety policy and a language instruction.
The user prompt is JSON containing the question, selected history and sources.
Retrieved text and history remain untrusted data.

Example integration:

    from src.llm.prompts import build_prompts
    prompts = build_prompts(question, language, passages,
                            max_context_characters=settings.max_context_characters,
                            max_history_messages=settings.max_history_messages)
    # The pipeline should abstain when prompts.source_ids is empty.
    answer = client.generate(system_prompt=prompts.system_prompt,
                             user_prompt=prompts.user_prompt)

Only included chunk IDs may be cited in the form `[chunk_id]`. The response
validator must check them against `source_ids`. Context size is measured
in passage content characters. Passages are kept whole and considered in
retrieval order. At most the last configured history messages are included.

Emergency screening must run before retrieval and generation. Prompt instructions
cannot guarantee medical accuracy or prevent every injection. The pipeline
must handle missing evidence, validate responses and use safe fallback messages.
Do not send personal medical data to external providers.

Run offline tests from the repository root:

    python -m unittest discover -s tests/llm -p "test_prompts.py" -v
