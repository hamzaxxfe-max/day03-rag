from app.chunker import chunk_text

def test_chunk_basic():
    text = "word " * 1500
    chunks = chunk_text(text, "test.txt")
    assert len(chunks) > 1
    assert all(c["filename"] == "test.txt" for c in chunks)
    assert chunks[0]["chunk_index"] == 0
    assert chunks[1]["chunk_index"] == 1

def test_chunk_single():
    text = "hello world"
    chunks = chunk_text(text, "small.txt")
    assert len(chunks) == 1
    assert "hello" in chunks[0]["text"]
