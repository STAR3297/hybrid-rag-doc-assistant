import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from rag_engine import ingest_pdf, answer_question

app = FastAPI(title="Hybrid RAG Technical Docs & Resume Matcher")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


@app.get("/health")
def health():
    return {"status": "ok", "groq_configured": bool(os.getenv("GROQ_API_KEY"))}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        chunks_added = ingest_pdf(tmp_path, source_name=file.filename)
        return {"filename": file.filename, "chunks_indexed": chunks_added}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/ask")
def ask(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return answer_question(req.question, top_k=req.top_k)