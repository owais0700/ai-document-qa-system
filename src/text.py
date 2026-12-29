"""Small text helpers shared by the whole project."""
import re

# common words that carry little meaning for search
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "when", "where", "why", "how", "in", "on", "of", "to", "for", "and",
    "or", "with", "by", "at", "from", "it", "its", "this", "that", "be",
    "as", "do", "does", "can", "i", "me", "my", "we", "you", "your",
}


def tokenize(text):
    """Lowercase words/numbers, stopwords removed."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def split_sentences(text):
    """Split text into sentences, keeping it simple."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 15]
