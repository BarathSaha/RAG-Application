"""
Local RAG — Web UI
------------------
Flask server that exposes the RAG pipeline via a clean browser chat interface.
Run: python web_app.py   (with .venv activated)
Then open: http://localhost:5000
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

# Re-use all RAG logic from app.py
from app import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DATA_DIR,
    EMBED_MODEL,
    GEN_MODEL,
    IS_VERCEL,
    _chat_compat,
    _strip_think_tags,
    check_ollama_models,
    generate_answer,
    get_collection,
    index_documents,
    load_documents,
    retrieve_chunks,
)

import chromadb
import ollama as ollama_client

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
_collection = None
_status = {"ready": False, "message": "Initialising…", "chunks": 0}
_lock = threading.Lock()


def _init_rag() -> None:
    """Load documents and index them in a background thread."""
    global _collection
    with _lock:
        _status["ready"] = False
        _status["message"] = "Checking Ollama models…"

    # Retry the model check a few times in case Ollama is still starting up
    max_attempts = 1 if IS_VERCEL else 10
    for attempt in range(1, max_attempts + 1):
        if check_ollama_models():
            break
        if attempt < max_attempts:
            with _lock:
                _status["message"] = (
                    f"Waiting for Ollama models… (attempt {attempt + 1}/{max_attempts})"
                )
            time.sleep(3)
        else:
            with _lock:
                _status["message"] = (
                    "Ollama models missing. "
                    f"Run: ollama pull {EMBED_MODEL} and ensure {GEN_MODEL} is available."
                )
            return

    with _lock:
        _status["message"] = "Loading and indexing documents…"

    try:
        chunks = load_documents()
        collection = get_collection()

        if chunks:
            index_documents(collection, chunks)

        count = collection.count()
        _collection = collection
    except Exception as exc:
        with _lock:
            _status["ready"] = False
            _status["message"] = f"Indexing error: {exc}"
        print(f"[error] RAG initialisation failed: {exc}")
        return

    with _lock:
        _status["ready"] = count > 0
        _status["chunks"] = count
        if count == 0:
            _status["message"] = (
                f"No documents indexed. Add .pdf or .txt files to '{DATA_DIR}/' and re-index."
            )
        else:
            _status["message"] = f"Ready — {count} chunk(s) indexed."


# ---------------------------------------------------------------------------
# Auto-recovery: retry initialisation while Ollama is unavailable
# ---------------------------------------------------------------------------

def _auto_recover() -> None:
    """Retry _init_rag in the background when the failure is Ollama-related
    (Ollama not running yet, or models still being pulled). Idempotent."""
    backoff = 10
    while True:
        time.sleep(backoff)
        with _lock:
            ready = _status["ready"]
            msg = _status["message"].lower()

        if ready:
            backoff = 10
            continue

        ollama_related = (
            "ollama" in msg
            or "missing" in msg
            or "error" in msg
            or "cannot" in msg
        )
        if not ollama_related:
            continue

        print("[recovery] Retrying RAG initialisation…")
        _init_rag()
        backoff = min(backoff * 2, 60)


# ---------------------------------------------------------------------------
# Serverless bootstrap
# ---------------------------------------------------------------------------

def _bootstrap_from_index() -> bool:
    """Open the (bundled) vector index without contacting Ollama.

    On Vercel the app runs as a serverless function, so the __main__ block
    below never executes. Seeding readiness from the committed index keeps
    cold starts fast and avoids re-embedding every document.
    """
    global _collection
    try:
        collection = get_collection()
        count = collection.count()
    except Exception as exc:
        print(f"[warn] Could not open existing index: {exc}")
        return False

    if count == 0:
        return False

    with _lock:
        _collection = collection
        _status["ready"] = True
        _status["chunks"] = count
        _status["message"] = f"Ready — {count} chunk(s) indexed."
    return True


if IS_VERCEL and not _bootstrap_from_index():
    print("[info] No bundled index found; trigger /api/reindex after adding documents.")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    with _lock:
        return jsonify(
            {
                "ready": _status["ready"],
                "message": _status["message"],
                "chunks": _status["chunks"],
                "gen_model": GEN_MODEL,
                "embed_model": EMBED_MODEL,
                "data_dir": str(DATA_DIR),
                "documents": _get_document_list(),
            }
        )


def _get_document_list() -> list[dict]:
    """Return info about files currently in data/."""
    docs = []
    if DATA_DIR.exists():
        for f in sorted(DATA_DIR.rglob("*")):
            if f.is_file() and f.suffix.lower() in {".pdf", ".txt"}:
                docs.append(
                    {
                        "name": f.name,
                        "size_kb": round(f.stat().st_size / 1024, 1),
                        "type": f.suffix.upper().lstrip("."),
                    }
                )
    return docs


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    with _lock:
        ready = _status["ready"]

    if not ready or _collection is None:
        return jsonify(
            {"error": "The RAG index is not ready yet. Please wait or re-index."}
        ), 503

    try:
        chunks = retrieve_chunks(_collection, question)

        if not chunks:
            return jsonify(
                {
                    "answer": "The information was not found in the indexed documents.",
                    "sources": [],
                }
            )

        answer = generate_answer(question, chunks)

        # Deduplicated sources
        seen: set[str] = set()
        sources = []
        for c in chunks:
            key = f"{c['source']}|{c['page']}"
            if key not in seen:
                seen.add(key)
                sources.append({"file": c["source"], "page": c["page"]})

        return jsonify({"answer": answer, "sources": sources})

    except Exception as exc:
        print(f"[error] /api/chat failed: {exc}")
        return jsonify({"error": f"An internal error occurred: {exc}"}), 500


@app.route("/api/chat/common", methods=["POST"])
def api_chat_common():
    """Common Chatbot — direct LLM response, no RAG retrieval."""
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    history = data.get("history", [])

    if not question:
        return jsonify({"error": "Please enter a message."}), 400

    # Build conversation messages
    system_msg = {
        "role": "system",
        "content": (
            "You are NIVY AI, a helpful, friendly, and knowledgeable AI assistant. "
            "You can answer any general question the user asks. "
            "Be concise, accurate, and conversational. "
            "If you are unsure about something, say so honestly."
        ),
    }

    messages = [system_msg]
    # Append recent conversation history (last 10 turns max)
    for entry in history[-10:]:
        role = entry.get("role", "user")
        content = entry.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": question})

    try:
        answer = _strip_think_tags(_chat_compat(GEN_MODEL, messages))
        return jsonify({"answer": answer})
    except Exception as exc:
        return jsonify(
            {"error": f"Could not generate a response: {exc}"}
        ), 500


@app.route("/api/reindex", methods=["POST"])
def api_reindex():
    """Trigger a re-index in the background."""
    thread = threading.Thread(target=_init_rag, daemon=True)
    thread.start()
    return jsonify({"message": "Re-indexing started…"})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  Local RAG Web UI")
    print("  Starting at http://localhost:5000")
    print("=" * 60)

    # Index documents in background so the server starts instantly
    thread = threading.Thread(target=_init_rag, daemon=True)
    thread.start()

    # Keep retrying automatically until Ollama + models become available
    threading.Thread(target=_auto_recover, daemon=True).start()

    app.run(host="0.0.0.0", port=5000, debug=False)
