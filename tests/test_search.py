import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search import DocumentIndex, chunk_text  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


def test_chunks_overlap():
    words = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_text(words, size=40, overlap=10)
    assert len(chunks) >= 3
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]


def test_retention_question_finds_retention_policy():
    hits = DocumentIndex(DOCS).search("how long is research data kept", k=1)
    assert hits and hits[0]["source"] == "data_retention.txt"


def test_unrelated_query_returns_nothing_strong():
    hits = DocumentIndex(DOCS).search("zebra submarine lasagna", k=3)
    assert hits == []
