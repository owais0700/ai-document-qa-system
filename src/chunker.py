"""Split documents into overlapping chunks.

Overlap matters: if an answer sits on the border of two chunks,
the overlap keeps it whole in at least one of them.
"""
from .text import split_sentences


def chunk_document(doc_id, title, text, max_words=90, overlap_sentences=1):
    """Return list of chunk dicts for one document."""
    sentences = split_sentences(text)
    chunks = []
    current = []
    current_words = 0

    def flush():
        if current:
            body = " ".join(current)
            chunks.append({
                "chunk_id": f"{doc_id}#c{len(chunks) + 1}",
                "doc_id": doc_id,
                "title": title,
                "text": body,
            })

    for sentence in sentences:
        words = len(sentence.split())
        if current and current_words + words > max_words:
            flush()
            # keep last sentence(s) as overlap for the next chunk
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_words = sum(len(s.split()) for s in current)
        current.append(sentence)
        current_words += words
    flush()
    return chunks
