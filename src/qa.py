"""Question answering over documents.

Flow: question -> TF-IDF retrieval (top-k chunks) -> pick the best
sentences from those chunks -> answer with citations.

Guardrail: if the best chunk score is too low, we say "not found"
instead of guessing. A wrong confident answer is worse than no answer.
"""
import json
import os

from .chunker import chunk_document
from .text import split_sentences, tokenize
from .tfidf import TfidfIndex

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "documents.json")
MIN_CONFIDENCE = 0.08  # below this, treat as not found


class DocumentQA:
    def __init__(self, documents):
        self.documents = documents
        self.chunks = []
        for doc in documents:
            self.chunks.extend(
                chunk_document(doc["doc_id"], doc["title"], doc["text"])
            )
        self.index = TfidfIndex(self.chunks)

    @classmethod
    def from_sample_data(cls):
        with open(DATA_PATH, encoding="utf-8") as f:
            return cls(json.load(f))

    def ask(self, question, top_k=3):
        results = self.index.search(question, top_k=top_k)
        if not results or results[0][1] < MIN_CONFIDENCE:
            return {
                "question": question,
                "answer": "Not found in the documents.",
                "found": False,
                "confidence": results[0][1] if results else 0.0,
                "citations": [],
            }
        # extractive answer: best-matching sentences from top chunks
        question_words = set(tokenize(question))
        picked = []
        for chunk, score in results:
            for sentence in split_sentences(chunk["text"]):
                # weight matched words by IDF: rare words like
                # "overfitting" matter more than common words
                matched = question_words & set(tokenize(sentence))
                overlap = sum(self.index.idf.get(w, 0) for w in matched)
                if overlap:
                    picked.append((overlap, score, sentence, chunk))
        picked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen = picked[:2]
        answer = " ".join(item[2] for item in chosen)
        citations = []
        seen = set()
        for _, score, _, chunk in chosen:
            if chunk["chunk_id"] not in seen:
                seen.add(chunk["chunk_id"])
                citations.append({
                    "chunk_id": chunk["chunk_id"],
                    "title": chunk["title"],
                    "score": score,
                })
        return {
            "question": question,
            "answer": answer,
            "found": True,
            "confidence": results[0][1],
            "citations": citations,
        }

    def list_documents(self):
        return [
            {"doc_id": d["doc_id"], "title": d["title"],
             "chunks": sum(1 for c in self.chunks if c["doc_id"] == d["doc_id"])}
            for d in self.documents
        ]
