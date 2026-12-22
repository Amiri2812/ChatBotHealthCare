
import re
import unicodedata


def preprocess_text(text: str) -> str:
    """
    Normalize text before intent classification.

    Supports French, English and Arabic.

    The original text must be preserved separately because
    medical NER uses the original text to calculate entity offsets.

    Args:
        text: Original input text.

    Returns:
        Normalized text.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Normalize Unicode characters (e.g. equivalent accented forms).
    text = unicodedata.normalize("NFC", text)

    # Remove invisible control and formatting characters.
    text = "".join(
        char for char in text
        if unicodedata.category(char) not in {"Cc", "Cf"}
        or char in "\n\t"
    )

    # Convert to lowercase.
    text = text.lower()

    # Replace line breaks and tabs with spaces.
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces.
    text = text.strip()

    return text
