"""Real-data integration smoke test (not an additional scored evaluation)."""
import json

from src.rag.retriever import SELECTED_CONFIG, retrieve


def main():
    config = json.loads(SELECTED_CONFIG.read_text(encoding="utf-8"))
    top_k = int(config["top_k"])
    examples = (
        ("fr", "Informations générales sur le diabète de type 2."),
        ("en", "General information about asthma."),
        ("ar", "معلومات عامة عن ارتفاع ضغط الدم"),
        ("fr", "Quel est le prix d'un billet de train ?"),
    )
    answered = 0
    for i, (lang, question) in enumerate(examples):
        # Exercise the actual backend adapter when available in the shared repo.
        from src.chatbot.rag_adapter import retrieve_evidence
        results = retrieve_evidence(query=question, language=lang, top_k=top_k)
        assert len(results) <= top_k
        direct = retrieve(question, lang, top_k)
        assert len(direct) <= top_k
        print(json.dumps({"language": lang, "scope": "medical" if i < 3 else "out_of_scope",
                          "count": len(results), "sources": [
                              {k: r[k] for k in ("doc_id", "title", "source", "url", "language", "score")}
                              for r in results]}, ensure_ascii=True, indent=2))
        if i < 3 and results:
            answered += 1
        if i == 3 and results:
            print("WARNING: OOS query retrieved sources; abstention needs more independent validation.")
    if answered == 0:
        raise RuntimeError("No sources for any medical smoke query. Investigate before handoff.")
    print("Integration contract OK; this smoke test does not establish medical accuracy.")


if __name__ == "__main__":
    main()
