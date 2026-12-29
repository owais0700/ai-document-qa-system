# AI Document Q&A System

Ask questions over a set of documents and get answers **with citations** — RAG-style retrieval built from scratch in pure Python, no external APIs and no ML libraries.

**▶ Live demo:** https://owais0700.github.io/ai-document-qa-system/

**Author:** Raja Owais Khan — BSc AI graduate, Islamic University of Science and Technology (IUST)
[GitHub @owais0700](https://github.com/owais0700) · [LinkedIn](https://linkedin.com/in/raja-owais-khan2005)

## How it works

```
Documents ──► Chunker (overlap) ──► TF-IDF index (from scratch)
                                          │
Question ──► tokenize ──► cosine retrieval (top-k chunks)
                                          │
                          extractive answer + citations + confidence
                                          │
                          low confidence ──► "Not found" (no guessing)
```

1. **Chunking with overlap** — documents split into ~90-word chunks; the last sentence repeats in the next chunk so answers on a border are not lost.
2. **TF-IDF from scratch** — rare words get higher weight (IDF), vectors are normalised, cosine similarity ranks chunks.
3. **Extractive answers** — the best-matching sentences (IDF-weighted) from the top chunks form the answer, each with a citation like `jkpsi-guide#c1`.
4. **Guardrail** — if the best chunk scores below the confidence threshold, the system replies "Not found in the documents" instead of hallucinating.

## Sample corpus

6 sample documents (labelled sample notes): JKPSI guide, SSC CGL guide, ML basics, Python notes, Kashmir tourism, Indian polity → 7 chunks. Replace `data/documents.json` with your own documents in the same format.

## Run it

```bash
python3 -m src.demo        # CLI demo questions
python3 -m src.evaluate    # retrieval evaluation
python3 -m src.api         # REST API on localhost:8000
python3 -m unittest discover tests
```

API: `GET /health`, `GET /documents`, `POST /ask {"question": "..."}`

Example:

```json
{"question": "What is overfitting?",
 "answer": "Overfitting happens when a model memorises training data and fails on new data.",
 "found": true, "confidence": 0.1196,
 "citations": [{"chunk_id": "ml-basics#c1", "title": "Machine Learning Basics (sample notes)", "score": 0.1196}]}
```

## Results (real, from `src.evaluate`)

| Metric | Value |
|---|---|
| Labelled questions | 18 |
| Retrieval accuracy@1 | 18/18 = 1.000 |
| Retrieval accuracy@3 | 18/18 = 1.000 |
| Unit tests | 14 passed |

Honest note: the corpus is small (6 short documents) and questions share vocabulary with the notes, so perfect retrieval here does **not** mean perfect on large real-world corpora.

## Limitations

- Keyword retrieval only: synonyms and paraphrases with no shared words will miss (embeddings would fix this).
- Extractive answers quote sentences; they do not summarise or reason like an LLM.
- In-memory index; a large corpus would need a vector database and persistence.
- No stemming ("run" vs "running" are different tokens).

## Project structure

```
src/text.py       tokenizing, stopwords, sentence splitting
src/chunker.py    overlapping chunks with ids
src/tfidf.py      TF-IDF index + cosine search, from scratch
src/qa.py         retrieval + extractive answer + guardrail
src/api.py        REST API (http.server, stdlib only)
src/demo.py       CLI demo
src/evaluate.py   labelled evaluation
data/documents.json  sample corpus
tests/test_qa.py  14 unit tests
```

Zero dependencies — Python 3 standard library only.
