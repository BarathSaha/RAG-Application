"""
Local RAG Application
---------------------
Stack  : Ollama (qwen3:4b + nomic-embed-text) + lightweight vector store + PyMuPDF
Purpose: Answer questions from local PDF/TXT documents entirely offline.
Usage  : python app.py
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

import pymupdf as fitz  # PyMuPDF (pymupdf >= 1.24 uses this import)
import ollama

# OCR support - try EasyOCR first (pure Python), then Tesseract as fallback
_ocr_engine = None  # will be set below

# Try EasyOCR (no system binary needed - pure Python via PyTorch)
try:
    import easyocr as _easyocr_mod
    _ocr_engine = "easyocr"
    _easyocr_reader = None  # lazy-init to avoid slow startup

    def _get_easyocr_reader():
        global _easyocr_reader
        if _easyocr_reader is None:
            print("  [info] Initialising EasyOCR (first run downloads ~100 MB of models)...")
            _easyocr_reader = _easyocr_mod.Reader(["en"], gpu=False, verbose=False)
        return _easyocr_reader

except ImportError:
    pass

# Fallback: Tesseract via pytesseract
if _ocr_engine is None:
    try:
        import pytesseract as _pytesseract_mod
        _tess_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        for _p in _tess_paths:
            if os.path.isfile(_p):
                _pytesseract_mod.pytesseract.tesseract_cmd = _p
                break
        _ocr_engine = "tesseract"
    except ImportError:
        pass

OCR_AVAILABLE = _ocr_engine is not None
if OCR_AVAILABLE:
    print(f"  [info] OCR engine: {_ocr_engine}")
else:
    print("  [warn] No OCR engine found. Run: pip install easyocr")


def _ocr_page(page: fitz.Page, page_num: int, pdf_name: str) -> str:
    """
    Render a PDF page to image and run OCR (EasyOCR or Tesseract fallback).
    Returns extracted text or empty string on failure.
    """
    if not OCR_AVAILABLE:
        return ""
    try:
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img_data = pix.tobytes("png")

        if _ocr_engine == "easyocr":
            import numpy as np
            from PIL import Image
            pil_img = Image.open(io.BytesIO(img_data))
            img_array = np.array(pil_img)
            reader = _get_easyocr_reader()
            results = reader.readtext(img_array, detail=0, paragraph=True)
            text = "\n".join(results)
        else:
            from PIL import Image
            pil_img = Image.open(io.BytesIO(img_data))
            import pytesseract
            text = pytesseract.image_to_string(pil_img, lang="eng", config="--psm 3")

        return text.strip()
    except Exception as exc:
        print(f"  [warn] OCR failed on page {page_num} of {pdf_name}: {exc}")
        return ""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Serverless hosts (Vercel) only allow writes under /tmp, so keep the vector
# store there and seed it from the bundled index on cold start.
IS_VERCEL       = bool(os.environ.get("VERCEL"))
BUNDLED_VECTOR_FILE = Path(__file__).resolve().parent / "vector_store" / "index.json"
DATA_DIR        = Path(os.environ.get("RAG_DATA_DIR", "data"))
VECTOR_DIR      = Path(
    os.environ.get(
        "RAG_VECTOR_DIR",
        "/tmp/vector_store" if IS_VERCEL else ".rag_index",
    )
)
VECTOR_FILE     = VECTOR_DIR / "index.json"
EMBED_MODEL     = "nomic-embed-text"
GEN_MODEL       = "qwen3:4b"
CHUNK_SIZE      = 700   # characters
CHUNK_OVERLAP   = 100   # characters
TOP_K           = 3     # number of chunks to retrieve

# ---------------------------------------------------------------------------
# 1. File reading helpers
# ---------------------------------------------------------------------------

def read_txt(path: Path) -> str:
    """Read a plain-text file, returning its contents as a string."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        print(f"  [warn] Could not read {path.name}: {exc}")
        return ""

def read_pdf(path: Path) -> list[tuple[str, int]]:
    """
    Extract text from a PDF page by page using PyMuPDF.
    Falls back to Tesseract OCR for image-only pages.

    Returns a list of (page_text, page_number) tuples (1-indexed).
    """
    pages: list[tuple[str, int]] = []
    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        print(f"  [warn] Cannot open PDF {path.name}: {exc}")
        return pages

    ocr_pages = 0
    skipped_pages = 0

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text().strip()

        if text:
            pages.append((text, page_num + 1))
        else:
            # Page has no selectable text — try OCR
            ocr_text = _ocr_page(page, page_num + 1, path.name)
            if ocr_text:
                pages.append((ocr_text, page_num + 1))
                ocr_pages += 1
            else:
                skipped_pages += 1

    doc.close()

    if not pages:
        if OCR_AVAILABLE:
            print(
                f"  [warn] No text extracted from {path.name} even with OCR. "
                "The PDF may be blank, encrypted, or in an unsupported language."
            )
        else:
            print(
                f"  [warn] No extractable text in {path.name}. "
                "Install pytesseract + Tesseract OCR to process scanned PDFs."
            )
    else:
        if ocr_pages:
            print(f"  [info] {path.name}: OCR applied to {ocr_pages} image-only page(s).")
        if skipped_pages:
            print(f"  [info] {path.name}: {skipped_pages} page(s) skipped (blank or unreadable).")

    return pages


# ---------------------------------------------------------------------------
# 2. Chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    source: str,
    page: Optional[int] = None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split text into overlapping chunks and attach metadata.

    Each returned dict has keys:
      - text   : the chunk string
      - source : filename
      - page   : page number (int) or None for TXT files
      - id     : stable SHA-256 hash of (source + page + text)
    """
    chunks: list[dict] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()

        if chunk:
            # Stable unique ID prevents duplicates on re-indexing
            raw_id = f"{source}|{page}|{chunk}"
            chunk_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()
            chunks.append(
                {
                    "text": chunk,
                    "source": source,
                    "page": page,
                    "id": chunk_id,
                }
            )

        # Advance, never go backwards (guards against infinite loops)
        next_start = start + chunk_size - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks


# ---------------------------------------------------------------------------
# 3. Ingest documents from data/
# ---------------------------------------------------------------------------

def load_documents() -> list[dict]:
    """Walk data/ and return all chunks from .txt and .pdf files."""
    if not DATA_DIR.exists():
        DATA_DIR.mkdir(parents=True)
        print(f"Created '{DATA_DIR}/' directory. Add your documents there and re-run.")
        return []

    all_chunks: list[dict] = []
    supported = {".txt", ".pdf"}
    found_any = False

    for file_path in sorted(DATA_DIR.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in supported:
            continue

        found_any = True
        print(f"  Reading: {file_path.name}")

        if file_path.suffix.lower() == ".txt":
            text = read_txt(file_path)
            if text:
                chunks = chunk_text(text, source=file_path.name, page=None)
                all_chunks.extend(chunks)
                print(f"    -> {len(chunks)} chunk(s) from TXT")

        elif file_path.suffix.lower() == ".pdf":
            pages = read_pdf(file_path)
            pdf_chunks = 0
            for page_text, page_num in pages:
                chunks = chunk_text(page_text, source=file_path.name, page=page_num)
                all_chunks.extend(chunks)
                pdf_chunks += len(chunks)
            if pages:
                print(f"    -> {pdf_chunks} chunk(s) across {len(pages)} page(s) from PDF")

    if not found_any:
        print(
            f"No supported files (.txt, .pdf) found in '{DATA_DIR}/'. "
            "Add documents and re-run."
        )

    return all_chunks


# ---------------------------------------------------------------------------
# 4. Embedding helpers
# ---------------------------------------------------------------------------

def embed_text(text: str) -> list[float]:
    """
    Embed a single string using nomic-embed-text via Ollama.
    Raises RuntimeError with an actionable message on failure.
    Works with both new (>=0.3) and old (<0.3) ollama client versions.
    """
    try:
        try:
            response = ollama.embed(model=EMBED_MODEL, input=text)
        except AttributeError:
            # ollama < 0.3 has no .embed(); fall back to the legacy API
            legacy = ollama.embeddings(model=EMBED_MODEL, prompt=text)
            embedding = (
                legacy.get("embedding") if isinstance(legacy, dict)
                else getattr(legacy, "embedding", None)
            )
            if not embedding:
                raise RuntimeError("Ollama returned an empty embedding.")
            return embedding

        embeddings = getattr(response, "embeddings", None)
        if embeddings is None and isinstance(response, dict):
            embeddings = response.get("embeddings", [])
        if not embeddings:
            raise RuntimeError("Ollama returned an empty embedding list.")
        return embeddings[0]
    except ollama.ResponseError as exc:
        raise RuntimeError(
            f"Ollama model '{EMBED_MODEL}' is unavailable: {exc}\n"
            f"Fix: run  ollama pull {EMBED_MODEL}  then restart the app."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Could not connect to Ollama (is it running?): {exc}\n"
            "Fix: start Ollama with  ollama serve  or open the Ollama app."
        ) from exc


# ---------------------------------------------------------------------------
# 5. Vector store — index and retrieve
# ---------------------------------------------------------------------------

def _seed_vector_store() -> None:
    """Copy the repo-bundled index into a writable location (e.g. /tmp on Vercel)."""
    try:
        if VECTOR_FILE.exists():
            return
        if BUNDLED_VECTOR_FILE.exists():
            VECTOR_FILE.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(BUNDLED_VECTOR_FILE, VECTOR_FILE)
            print(f"[info] Seeded vector store from bundled index into {VECTOR_FILE}")
    except Exception as exc:
        print(f"[warn] Could not seed vector store into {VECTOR_FILE}: {exc}")


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class VectorStore:
    """Minimal JSON-backed vector store (no heavy native dependencies).

    Implements the subset of the ChromaDB-style collection API used by this
    app:
    count(), upsert() and query().
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: list[dict] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.records = data.get("records", [])
        except Exception as exc:
            print(f"[warn] Could not read vector store {self.path}: {exc}")
            self.records = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"records": self.records}, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def count(self) -> int:
        return len(self.records)

    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> None:
        by_id = {r["id"]: r for r in self.records}
        for chunk_id, doc, emb, meta in zip(ids, documents, embeddings, metadatas):
            by_id[chunk_id] = {
                "id": chunk_id,
                "text": doc,
                "metadata": meta,
                "embedding": [float(x) for x in emb],
            }
        self.records = list(by_id.values())
        self._save()

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int = 3,
        include: Optional[list[str]] = None,
    ) -> dict:
        query_vec = query_embeddings[0]
        scored = [(_cosine(query_vec, r["embedding"]), r) for r in self.records]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = scored[:n_results]
        return {
            "documents": [[r["text"] for _, r in top]],
            "metadatas": [[r["metadata"] for _, r in top]],
            "distances": [[1.0 - sim for sim, _ in top]],
        }


def get_collection() -> VectorStore:
    """Open (or create) the persistent vector store."""
    _seed_vector_store()
    return VectorStore(VECTOR_FILE)


def index_documents(collection: VectorStore, chunks: list[dict]) -> None:
    """
    Embed and upsert chunks into the vector store.
    Upsert (not insert) prevents duplicate chunks on repeated runs.
    """
    if not chunks:
        return

    print(f"\nIndexing {len(chunks)} chunk(s) into the vector store...")
    batch_size = 50

    for batch_start in range(0, len(chunks), batch_size):
        batch = chunks[batch_start: batch_start + batch_size]

        ids       = [c["id"]   for c in batch]
        documents = [c["text"] for c in batch]
        metadatas = [
            {
                "source": c["source"],
                "page":   str(c["page"]) if c["page"] is not None else "N/A",
            }
            for c in batch
        ]

        try:
            embeddings = [embed_text(doc) for doc in documents]
        except RuntimeError as exc:
            print(f"\n[error] Embedding failed: {exc}")
            raise

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        done = min(batch_start + batch_size, len(chunks))
        print(f"  Upserted {done}/{len(chunks)} chunks...", end="\r")

    print(f"  Done -- {len(chunks)} chunk(s) indexed.          ")


def retrieve_chunks(
    collection: VectorStore, query: str, top_k: int = TOP_K
) -> list[dict]:
    """
    Embed the user query and return the top-k most relevant chunks.
    """
    try:
        query_embedding = embed_text(query)
    except RuntimeError as exc:
        print(f"[error] {exc}")
        return []

    count = collection.count()
    if count == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
        include=["documents", "metadatas"],
    )

    chunks: list[dict] = []
    docs  = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    for doc, meta in zip(docs, metas):
        chunks.append(
            {
                "text":   doc,
                "source": meta.get("source", "unknown"),
                "page":   meta.get("page", "N/A"),
            }
        )
    return chunks


# ---------------------------------------------------------------------------
# 6. Answer generation
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided "
    "document context below. Follow these rules:\n"
    "1. Base your answer on the information in the context.\n"
    "2. If the context contains relevant information, provide a clear and helpful answer.\n"
    "3. If the context truly does not contain any information related to the question, "
    "   say: 'The information was not found in the indexed documents.'\n"
    "4. Do NOT invent facts that are not present in the context.\n"
    "5. Keep your answer concise and factual.\n"
    "6. Do NOT include any internal reasoning, thinking tags, or meta-commentary."
)


import re

def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks that qwen3 models emit."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned if cleaned else text


def _chat_compat(model: str, messages: list) -> str:
    """
    Call ollama.chat and return the assistant content, compatible with both
    new (object-style, >=0.3) and old (dict-style, <0.3) client versions.
    Raises on failure so callers can handle errors.
    """
    response = ollama.chat(model=model, messages=messages)
    content = getattr(response, "message", None)
    if content is not None:
        content = content.content
    elif isinstance(response, dict):
        content = (response.get("message") or {}).get("content")
    return (content or "").strip()


def generate_answer(question: str, context_chunks: list[dict]) -> str:
    """Send question + retrieved context to qwen3:4b and return the answer."""
    if not context_chunks:
        return "The information was not found in the indexed documents."

    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        page_info = f" (page {chunk['page']})" if chunk["page"] != "N/A" else ""
        context_parts.append(
            f"[Excerpt {i} -- {chunk['source']}{page_info}]\n{chunk['text']}"
        )
    context_str = "\n\n".join(context_parts)

    user_message = f"Context:\n{context_str}\n\nQuestion: {question}"

    try:
        raw = _chat_compat(
            GEN_MODEL,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
        )
        return _strip_think_tags(raw)
    except ollama.ResponseError as exc:
        return (
            f"[error] Generation model '{GEN_MODEL}' is unavailable: {exc}\n"
            f"Fix: run  ollama pull {GEN_MODEL}  then restart."
        )
    except Exception as exc:
        return (
            f"[error] Could not connect to Ollama: {exc}\n"
            "Fix: start Ollama with  ollama serve  or open the Ollama app."
        )


# ---------------------------------------------------------------------------
# 7. Pre-flight model check
# ---------------------------------------------------------------------------

def check_ollama_models() -> bool:
    """
    Verify that both required Ollama models are available locally.
    Returns True if both are present, False otherwise.
    Works with both new (ListResponse) and old (dict) ollama client versions.
    """
    print("Checking Ollama models...")
    required = {GEN_MODEL, EMBED_MODEL}
    try:
        resp = ollama.list()

        # New clients (>= 0.4) return a ListResponse with .models objects;
        # old clients return a plain dict with a 'models' list of dicts.
        raw_models = getattr(resp, "models", None)
        if raw_models is None and isinstance(resp, dict):
            raw_models = resp.get("models", [])

        available_lower = set()
        for m in raw_models:
            full_name = getattr(m, "model", None)
            if full_name is None and isinstance(m, dict):
                full_name = m.get("model") or m.get("name")
            if not full_name:
                continue

            # Normalise: strip the :tag suffix so "nomic-embed-text:latest"
            # matches the config name "nomic-embed-text"
            base_name = full_name.split(":")[0].lower()
            available_lower.add(base_name)
            available_lower.add(full_name.lower())  # also keep full name

        missing = [m for m in required if m.lower().split(":")[0] not in available_lower and m.lower() not in available_lower]
        if missing:
            print(
                f"[error] Missing Ollama model(s): {', '.join(missing)}\n"
                "Fix: run the following command(s) and try again:\n"
                + "\n".join(f"  ollama pull {m}" for m in missing)
            )
            return False
        print(f"  OK: {GEN_MODEL} and {EMBED_MODEL} are available.")
        return True
    except Exception as exc:
        print(
            f"[error] Cannot reach Ollama: {exc}\n"
            "Fix: start Ollama with  ollama serve  (or open the Ollama desktop app)."
        )
        return False


# ---------------------------------------------------------------------------
# 8. Main entry point -- terminal chatbot loop
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  Local RAG -- powered by Ollama + a lightweight vector store")
    print("=" * 60)

    # Pre-flight: verify Ollama is up and models exist
    if not check_ollama_models():
        sys.exit(1)

    # Load and index documents
    print(f"\nLoading documents from '{DATA_DIR}/'...")
    chunks = load_documents()

    collection = get_collection()

    if chunks:
        index_documents(collection, chunks)
    else:
        doc_count = collection.count()
        if doc_count > 0:
            print(
                f"\nNo new documents found. The vector store already holds "
                f"{doc_count} chunk(s) from previous runs. Using existing index."
            )
        else:
            print(
                "\nNo documents indexed and the vector store is empty. "
                f"Add .txt or .pdf files to '{DATA_DIR}/' and re-run."
            )

    total_chunks = collection.count()
    print(f"\nTotal chunks in vector store: {total_chunks}")

    if total_chunks == 0:
        print("Nothing to query. Exiting.")
        sys.exit(0)

    # Chat loop
    print("\n" + "=" * 60)
    print("  Ask questions about your documents.")
    print("  Type  'exit'  or  'quit'  to stop.")
    print("=" * 60 + "\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            print("  (Please enter a question.)\n")
            continue

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # Retrieve relevant chunks
        chunks_found = retrieve_chunks(collection, question)

        if not chunks_found:
            print("\nAssistant: The information was not found in the indexed documents.\n")
            continue

        # Generate answer
        print("\nAssistant: ", end="", flush=True)
        answer = generate_answer(question, chunks_found)
        print(answer)

        # Show source citations (deduplicated)
        seen: set[str] = set()
        print("\nSources:")
        for chunk in chunks_found:
            page_info = f", page {chunk['page']}" if chunk["page"] != "N/A" else ""
            citation = f"  * {chunk['source']}{page_info}"
            if citation not in seen:
                print(citation)
                seen.add(citation)
        print()


if __name__ == "__main__":
    main()
