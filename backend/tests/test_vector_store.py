import pytest
from app.vector_store import add_chunks, search, reset

pytestmark = pytest.mark.asyncio

async def test_add_and_search():
    reset()
    chunks = [{"id": "1", "text": "python is a programming language", "filename": "a.txt", "chunk_index": 0}]
    emb = [[0.1] * 768]
    await add_chunks(chunks, emb)
    results = await search([0.1] * 768, top_k=1)
    assert len(results) >= 1
    assert "python" in results[0]["text"]

async def test_search_empty():
    reset()
    results = await search([0.0] * 768, top_k=3)
    assert len(results) == 0
