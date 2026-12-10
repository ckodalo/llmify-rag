
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from rag_engine import ingest_document, answer_question

app = FastAPI(title="LLMify RAG Engine")

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


class QuestionRequest(BaseModel):
    question: str


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    original_name = Path(file.filename or "").name
    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, TXT, and Markdown files are supported"
        )

    document_id = uuid4().hex
    path = UPLOAD_DIR / f"{document_id}{extension}"

    # Prototype only: production needs upload size limits,
    # content validation, and malware scanning.
    try:
        with path.open("wb") as output:
            while data := await file.read(1024 * 1024):
                output.write(data)

        result = ingest_document(str(path), document_id)
        return {"filename": original_name, **result}
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask")
def ask_question(request: QuestionRequest):
    return answer_question(request.question)


@app.get("/health")
def health():
    return {"status": "running", "service": "llmify-rag"}
