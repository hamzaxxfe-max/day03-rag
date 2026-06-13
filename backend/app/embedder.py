from google import genai
from app.config import settings

_client = None

def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client

async def embed_text(text: str) -> list[float]:
    client = _get_client()
    result = await client.aio.models.embed_content(
        model="text-embedding-004",
        contents=text,
    )
    return result.embeddings[0].values if result.embeddings else [0.0] * 768

async def embed_batch(texts: list[str]) -> list[list[float]]:
    client = _get_client()
    result = await client.aio.models.embed_content(
        model="text-embedding-004",
        contents=texts,
    )
    return [e.values for e in (result.embeddings or [])]
