import numpy as np

from semantic_rag.embeddings import HashingEmbedder
from semantic_rag.retriever import KnowledgeBase, chunk_text
from semantic_rag.router import ComplexityRouter
from semantic_rag.sample_data import DOCS


def test_embeddings_are_normalised_and_deterministic():
    e = HashingEmbedder()
    a = e.embed(["How do I reset my password?"])[0]
    b = e.embed(["How do I reset my password?"])[0]
    assert np.isclose(np.linalg.norm(a), 1.0, atol=1e-5)
    assert np.allclose(a, b)


def test_paraphrase_closer_than_unrelated():
    e = HashingEmbedder()
    q, para, other = e.embed([
        "How do I reset my password?",
        "reset my account password",
        "How do I change my email address?",
    ])
    assert q @ para > q @ other


def test_chunk_text_overlap_and_small_input():
    assert chunk_text("short text") == ["short text"]
    text = " ".join(str(i) for i in range(100))
    chunks = chunk_text(text, size=40, overlap=10)
    assert len(chunks) >= 3
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]


def test_retriever_finds_relevant_doc():
    e = HashingEmbedder()
    kb = KnowledgeBase(e)
    kb.add_documents(DOCS)
    top = kb.search(e.embed(["How do I reset my password?"])[0], k=1)[0][0]
    assert "reset your password" in top


def test_router_simple_vs_complex():
    r = ComplexityRouter(threshold=0.45)
    simple = r.route("How do I reset my password?")
    complex_ = r.route("Compare the Free and Pro plans in detail and explain which suits a startup")
    assert simple.tier == "small"
    assert complex_.tier == "large"
    assert complex_.reasons and complex_.score > simple.score
