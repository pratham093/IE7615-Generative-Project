import re
import unicodedata

from .config import MAX_WORDS, MIN_WORDS


def clean_caption(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = text.strip(" .")
    return text[:1].upper() + text[1:]


def is_usable(text):
    return MIN_WORDS <= len(text.split()) <= MAX_WORDS and any(c.isalpha() for c in text)


def clean_captions(raw):
    """Normalise each caption, drop too short or too long ones and duplicates within the image."""
    kept, seen = [], set()
    for caption in raw:
        caption = clean_caption(caption)
        key = caption.lower()
        if is_usable(caption) and key not in seen:
            seen.add(key)
            kept.append(caption)
    return kept
