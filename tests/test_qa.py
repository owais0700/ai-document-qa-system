"""Unit tests: python3 -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.chunker import chunk_document
from src.qa import DocumentQA
from src.text import split_sentences, tokenize
from src.tfidf import TfidfIndex


class TestText(unittest.TestCase):
    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("What is the exam?"), ["exam"])

    def test_tokenize_lowercase(self):
        self.assertIn("jkpsi", tokenize("JKPSI Exam"))

    def test_split_sentences(self):
        parts = split_sentences("First sentence here. Second sentence here.")
        self.assertEqual(len(parts), 2)


class TestChunker(unittest.TestCase):
    def test_chunk_ids(self):
        chunks = chunk_document("doc", "Title", "One long sentence here. " * 20,
                                max_words=30)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0]["chunk_id"], "doc#c1")

    def test_overlap_keeps_sentence(self):
        text = " ".join(f"Sentence number {i} has some words here." for i in range(12))
        chunks = chunk_document("d", "T", text, max_words=25, overlap_sentences=1)
        # last sentence of chunk 1 should repeat in chunk 2
        last = split_sentences(chunks[0]["text"])[-1]
        self.assertIn(last, chunks[1]["text"])


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = DocumentQA.from_sample_data()

    def test_documents_loaded(self):
        self.assertEqual(len(self.qa.documents), 6)
        self.assertGreaterEqual(len(self.qa.chunks), 6)

    def test_jkpsi_question(self):
        result = self.qa.ask("What is negative marking in JKPSI?")
        self.assertTrue(result["found"])
        self.assertEqual(result["citations"][0]["chunk_id"].split("#")[0],
                         "jkpsi-guide")

    def test_cgl_question(self):
        result = self.qa.ask("How many questions in SSC CGL Tier 1?")
        self.assertTrue(result["found"])
        self.assertIn("100", result["answer"])

    def test_ml_question(self):
        result = self.qa.ask("What is overfitting in machine learning?")
        self.assertTrue(result["found"])

    def test_not_found_guardrail(self):
        result = self.qa.ask("What is the capital of France?")
        self.assertFalse(result["found"])
        self.assertEqual(result["citations"], [])

    def test_confidence_range(self):
        result = self.qa.ask("Article 21 right to life")
        self.assertGreater(result["confidence"], 0)
        self.assertLessEqual(result["confidence"], 1)

    def test_top_k_respected(self):
        results = self.qa.index.search("exam questions marks", top_k=2)
        self.assertLessEqual(len(results), 2)

    def test_empty_query(self):
        self.assertEqual(self.qa.index.search("the is a"), [])

    def test_list_documents(self):
        docs = self.qa.list_documents()
        self.assertEqual(len(docs), 6)
        self.assertTrue(all(d["chunks"] >= 1 for d in docs))


if __name__ == "__main__":
    unittest.main()
