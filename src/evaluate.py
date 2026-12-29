"""Evaluate retrieval on a labelled question set.

Each question has the doc_id that should answer it. We report
accuracy@1 (top chunk from correct doc) and accuracy@3.
Run: python3 -m src.evaluate
"""
from .qa import DocumentQA

LABELLED = [
    ("What is negative marking in JKPSI exam?", "jkpsi-guide"),
    ("Minimum height for JKPSI male candidates?", "jkpsi-guide"),
    ("1600 metre run time in physical test?", "jkpsi-guide"),
    ("How many questions in SSC CGL Tier 1?", "ssc-cgl-guide"),
    ("Which tier decides final merit in CGL?", "ssc-cgl-guide"),
    ("What is overfitting?", "ml-basics"),
    ("Difference between precision and recall?", "ml-basics"),
    ("Supervised learning uses labelled data?", "ml-basics"),
    ("How to define a function in Python?", "python-notes"),
    ("What are dictionaries in Python?", "python-notes"),
    ("Gulmarg famous for skiing and Gondola?", "kashmir-tourism"),
    ("Dal Lake houseboats Srinagar?", "kashmir-tourism"),
    ("Article 21 right to life?", "indian-polity"),
    ("Fundamental Rights Part 3 articles?", "indian-polity"),
    ("Constitution came into force 1950?", "indian-polity"),
    ("Pandas library tabular data?", "python-notes"),
    ("Tulip Garden spring Srinagar?", "kashmir-tourism"),
    ("Clustering unlabelled data?", "ml-basics"),
]


def main():
    qa = DocumentQA.from_sample_data()
    hit1 = hit3 = 0
    for question, expected in LABELLED:
        results = qa.index.search(question, top_k=3)
        doc_ids = [chunk["doc_id"] for chunk, _ in results]
        if doc_ids and doc_ids[0] == expected:
            hit1 += 1
        if expected in doc_ids:
            hit3 += 1
        else:
            print(f"MISS: {question} expected={expected} got={doc_ids}")
    total = len(LABELLED)
    print(f"Questions: {total}")
    print(f"Retrieval accuracy@1: {hit1}/{total} = {hit1 / total:.3f}")
    print(f"Retrieval accuracy@3: {hit3}/{total} = {hit3 / total:.3f}")


if __name__ == "__main__":
    main()
