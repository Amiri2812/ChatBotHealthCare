# Conversation memory

`ConversationMemory()` disables storage by default. It stores messages
only in process memory when explicitly enabled. There is no disk persistence
or logging in this module.

    from src.chatbot.memory import ConversationMemory

    memory = ConversationMemory(enabled=True, max_messages=6)
    session_id = memory.new_session_id()
    memory.append(session_id, "user", "Fictional example")
    history = memory.get_for_prompt(session_id, external_provider=False)
    memory.clear(session_id)

The API must authenticate callers and authorize each session before reading,
writing or deleting history. A session ID alone does not establish ownership.
The default limits are six messages, 256 sessions and 30 minutes since the
last write. Expiration is applied on the next access. Oversized messages are
not stored. Restarting the process clears all history. Separate workers do
not share this memory.

When using an external provider, `get_for_prompt(..., external_provider=True)`
returns an empty history. The pipeline must also prevent sending sensitive
data in the current question or retrieved context. Enabling storage can retain
identifiable information in RAM. Enable it only after an appropriate privacy
review and user consent. Use fictional data for experiments.

Run offline tests from the repository root:

    python -m unittest discover -s tests/chatbot -p "test_memory.py" -v
