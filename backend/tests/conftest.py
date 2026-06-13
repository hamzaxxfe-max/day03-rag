import pytest
from app.vector_store import reset

@pytest.fixture(autouse=True)
def clean_chroma():
    reset()
    yield
