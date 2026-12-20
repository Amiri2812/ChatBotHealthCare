"""Explicit, local-only smoke experiment using fictional multilingual questions."""
import argparse
from time import perf_counter

from src.common.config import load_settings
from src.llm.base import LLMError
from src.llm.medgemma_client import MedGemmaClient

QUESTIONS = {
    "fr": "À quoi sert la mesure de la tension artérielle ?",
    "en": "What is blood pressure measurement used for?",
    "ar": "ما فائدة قياس ضغط الدم؟",
}
SYSTEM = (
    "Provide brief general health information in the language of the question. "
    "Do not diagnose, prescribe or give personalized treatment advice. "
    "Acknowledge uncertainty. This is a fictional academic experiment."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true",
                        help="Confirm running the configured backend; Transformers may download weights")
    args = parser.parse_args()
    if not args.run:
        parser.error("Pass --run to load the model and run the three fictional prompts")
    settings = load_settings()
    client = MedGemmaClient(settings)
    try:
        for language, question in QUESTIONS.items():
            start = perf_counter()
            answer = client.generate(system_prompt=SYSTEM, user_prompt=question)
            print(f"\n[{language}] {perf_counter() - start:.2f}s\n{answer}")
    except LLMError as exc:
        print(f"MedGemma unavailable: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
