from pydantic import BaseModel

class DocUploadResponse(BaseModel):
    id: str
    chunks: int
    filename: str

class QueryRequest(BaseModel):
    question: str
    top_k: int = 3

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
