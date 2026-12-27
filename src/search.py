"""Chunk documents, index them with TF-IDF, and return the best matching passages.

This is keyword-weighted retrieval (TF-IDF with cosine similarity). It does not use
an LLM or embeddings, so it matches words, not meaning.
"""
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def chunk_text(text, size=40, overlap=10):
    words = text.split()
    chunks, step = [], size - overlap
    for start in range(0, max(len(words) - overlap, 1), step):
        chunk = " ".join(words[start:start + size])
        if chunk:
            chunks.append(chunk)
    return chunks


class DocumentIndex:
    def __init__(self, doc_dir):
        self.passages = []
        for path in sorted(Path(doc_dir).glob("*.txt")):
            for i, chunk in enumerate(chunk_text(path.read_text(encoding="utf8"))):
                self.passages.append({"source": path.name, "chunk": i, "text": chunk})
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([p["text"] for p in self.passages])

    def search(self, query, k=3):
        q = self.vectorizer.transform([query])
        scores = cosine_similarity(q, self.matrix)[0]
        ranked = scores.argsort()[::-1][:k]
        return [{**self.passages[i], "score": float(scores[i])} for i in ranked if scores[i] > 0]


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    index = DocumentIndex(base / "data" / "docs")
    query = " ".join(sys.argv[1:]) or "how long is research data kept"
    print(f"Query: {query}")
    for hit in index.search(query):
        print(f"- [{hit['score']:.2f}] {hit['source']} (chunk {hit['chunk']}): {hit['text'][:120]}...")
