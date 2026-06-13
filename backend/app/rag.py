from google import genai
from app.config import settings
from app.embedder import embed_text
from app.vector_store import search

_client = None

def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client

async def answer(question: str, top_k: int = 3) -> tuple[str, list[dict]]:
    q_emb = await embed_text(question)
    docs = await search(q_emb, top_k)

    context = "\n\n".join(d["text"] for d in docs)
    prompt = f"""Answer the question based on the context below.

Context:
{context}

Question: {question}

Answer concisely from the context. If the context doesn't contain relevant info, say so."""

    client = _get_client()
    resp = await client.aio.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
    )
    return resp.text or "No answer generated.", docs
