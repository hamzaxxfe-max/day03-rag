import uuid
from app.config import settings

def chunk_text(text: str, filename: str) -> list[dict]:
    chunks = []
    words = text.split()
    size = settings.chunk_size
    overlap = settings.chunk_overlap
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunk_words = words[start:end]
        chunks.append({
            "id": str(uuid.uuid4()),
            "text": " ".join(chunk_words),
            "filename": filename,
            "chunk_index": len(chunks),
        })
        start += size - overlap
    return chunks
