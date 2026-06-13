import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings

_client = None
_collection = None

def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client

def get_collection():
    global _collection
    if _collection is None:
        client = _get_client()
        _collection = client.get_or_create_collection("documents")
    return _collection

async def add_chunks(chunks: list[dict], embeddings: list[list[float]]):
    coll = get_collection()
    coll.add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        metadatas=[{"filename": c["filename"], "chunk_index": c["chunk_index"]} for c in chunks],
        documents=[c["text"] for c in chunks],
    )

async def search(query_embedding: list[float], top_k: int = 3) -> list[dict]:
    coll = get_collection()
    results = coll.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )
    docs = []
    if results["documents"]:
        for i, doc in enumerate(results["documents"][0]):
            docs.append({
                "text": doc,
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else 0,
            })
    return docs

def reset():
    global _collection
    try:
        client = _get_client()
        client.delete_collection("documents")
    except Exception:
        pass
    _collection = None
