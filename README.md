# Local RAG Application

A beginner-friendly, fully local Retrieval-Augmented Generation (RAG) app that answers questions from your own PDF and TXT files — no internet, no cloud APIs.

| Component | Details |
|---|---|
| Generation model | `qwen3:4b` via Ollama |
| Embedding model | `nomic-embed-text` via Ollama |
| Vector database | ChromaDB (local persistent) |
| PDF extraction | PyMuPDF (`fitz`) |
| Interface | Terminal chatbot |

---

## Prerequisites

- [Ollama](https://ollama.com) installed and running
- Python 3.11+
- `qwen3:4b` already pulled in Ollama

---

## Setup (Windows PowerShell)

```powershell
# 1. Navigate to project
E:
cd E:\AI-Projects\Local-RAG

# 2. Create and activate virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Pull the embedding model (if not already downloaded)
ollama pull nomic-embed-text

# 5. Verify both models are available
ollama list

# 6. Run the app
python app.py
```

> **If PowerShell activation is blocked**, run this once as Administrator:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

---

## Project Structure

```
Local-RAG/
├── app.py                # Main RAG application
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── data/                 # Place your .txt and .pdf files here
│   └── Dummy_Company_Policy_RAG_Test_Document.pdf
├── chroma_db/            # Auto-generated vector database (do not commit)
└── .venv/                # Python virtual environment (do not commit)
```

---

## Usage

1. Place `.txt` or `.pdf` files in the `data/` folder.
2. Run `python app.py`.
3. The app will index all documents on first run (subsequent runs reuse the existing index).
4. Ask questions in the terminal. Type `exit` or `quit` to stop.

```
You: How many casual leave days are allowed?
Assistant: A demo employee may take up to 12 casual leave days per calendar year.

Sources:
  * Dummy_Company_Policy_RAG_Test_Document.pdf, page 1
```

---

## How It Works

1. **Ingest** — reads `.txt` and `.pdf` files from `data/`.
2. **Chunk** — splits text into ~700-character chunks with 100-character overlap.
3. **Embed** — converts each chunk to a vector using `nomic-embed-text`.
4. **Store** — upserts vectors into ChromaDB (persistent, no duplicates).
5. **Retrieve** — on each question, embeds the query and finds the top-3 closest chunks.
6. **Generate** — sends the chunks + question to `qwen3:4b` with a strict prompt that forbids hallucination.
7. **Cite** — shows which file (and page) each answer came from.

---

## Re-indexing

Just run `python app.py` again. The app uses content-hash IDs, so re-running never creates duplicate chunks. To fully reset the index, delete the `chroma_db/` folder manually.

---

## Limitations (v1)

- Scanned/image-only PDFs require OCR (not included).
- No web UI (terminal only).
- No multi-user support.
- All processing is local — no cloud APIs used.
