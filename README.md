# LLMify RAG

LLMify RAG is a local FastAPI prototype for asking questions about your documents. Upload a PDF, plain text, or Markdown file, then ask a question in natural language. The API returns an answer and metadata for the passages it retrieved.

The project uses retrieval-augmented generation (RAG). It splits extracted text into overlapping chunks, creates embeddings with Ollama, and stores them in ChromaDB. For each question, it retrieves up to four relevant chunks and passes them to Qwen. The model is prompted to cite the excerpts and say when they do not support an answer.

## Run locally

Install Python and Ollama, and make sure Ollama is running. From the project directory, run these commands in PowerShell:

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5:3b

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart chromadb pymupdf ollama
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Open the interactive API docs at `http://127.0.0.1:8000/docs`.

## Upload and ask

Replace `handbook.pdf` with the path to your file, then ask a question about its contents:

```powershell
curl.exe -X POST http://127.0.0.1:8000/documents -F "file=@handbook.pdf"

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType 'application/json' `
  -Body (@{ question = 'How do I request annual leave?' } | ConvertTo-Json)
```

| Endpoint | What it does |
| --- | --- |
| `POST /documents` | Indexes one `.pdf`, `.txt`, or `.md` file and returns its document ID and chunk count. PDFs need extractable text. |
| `POST /ask` | Accepts a JSON body with a `question` field and returns `answer` and `sources`. Each source includes a document ID, stored filename, and chunk index. |
| `GET /health` | Reports whether the API is responding. |

Uploaded files are stored in `data/uploads/`. The searchable index is stored in `chroma_db/` and persists across restarts.
