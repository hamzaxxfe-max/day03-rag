from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from app.chunker import chunk_text
from app.embedder import embed_batch
from app.vector_store import add_chunks
from app.rag import answer

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
async def health():
    return {"status": "ok"}

@app.post("/api/documents/upload")
async def upload_doc(file: UploadFile = File(...)):
    text = (await file.read()).decode("utf-8")
    chunks = chunk_text(text, file.filename)
    embeddings = await embed_batch([c["text"] for c in chunks])
    await add_chunks(chunks, embeddings)
    return {"id": file.filename, "chunks": len(chunks), "filename": file.filename}

@app.post("/api/query")
async def query_docs(question: str, top_k: int = 3):
    ans, sources = await answer(question, top_k)
    return {"answer": ans, "sources": sources}
