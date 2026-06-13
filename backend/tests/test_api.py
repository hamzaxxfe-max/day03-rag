import pytest
from unittest.mock import patch
from httpx import ASGITransport, AsyncClient
from app.main import app

pytestmark = pytest.mark.asyncio

async def test_health():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

async def test_upload():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        with patch("app.main.embed_batch", return_value=[[0.0] * 768]):
            resp = await client.post("/api/documents/upload", files={"file": ("test.txt", "hello world python", "text/plain")})
            assert resp.status_code == 200
            data = resp.json()
            assert data["chunks"] >= 1
