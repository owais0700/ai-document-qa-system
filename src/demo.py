"""CLI demo: python3 -m src.demo"""
from .qa import DocumentQA

QUESTIONS = [
    "What is the negative marking in JKPSI?",
    "How many questions are in SSC CGL Tier 1?",
    "What is overfitting?",
    "Which place in Kashmir is famous for skiing?",
    "What does Article 21 protect?",
    "What is the capital of France?",  # not in documents -> guardrail
]


def main():
    qa = DocumentQA.from_sample_data()
    print(f"Loaded {len(qa.documents)} documents, {len(qa.chunks)} chunks\n")
    for question in QUESTIONS:
        result = qa.ask(question)
        print(f"Q: {question}")
        print(f"A: {result['answer']}")
        print(f"   confidence={result['confidence']} "
              f"citations={[c['chunk_id'] for c in result['citations']]}\n")


if __name__ == "__main__":
    main()
