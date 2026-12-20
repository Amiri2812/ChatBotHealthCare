# Safety screening

`src.chatbot.safety.assess_safety(text, language, nlp_result=None)` returns a
`SafetyDecision` with an action, reason code and optional user-facing message.

- `emergency` interrupts the workflow and provides immediate local emergency guidance.
- `clarify` interrupts generation to request clarification and give conditional urgent guidance.
- `continue` means the limited rules found no trigger. It does not establish safety.

Call this on the original user text before retrieval or LLM generation.
After NLP, call again with the NLP result as an additional signal. An explicit
text signal takes precedence over a classifier prediction. A high-confidence
urgent label can trigger clarification. The future pipeline must handle both
interruption actions without waiting for RAG or an LLM.

Rules cover a limited set of expressions in French, English and Arabic.
They can miss emergencies, misread negation, or overreact to educational
questions. Dialects, indirect wording and multiple symptoms need further
evaluation with qualified reviewers. The module has not been clinically
validated. Never use it to diagnose or rule out an emergency.

Reference material used for example warning signs

- https://www.nhs.uk/conditions/heart-attack/
- https://www.nhs.uk/conditions/stroke/symptoms/
- https://www.nhs.uk/conditions/anaphylaxis/
- https://www.nhs.uk/symptoms/shortness-of-breath/

Run the fictional offline tests from the repository root:

    python -m unittest discover -s tests/chatbot -p "test_safety.py" -v
