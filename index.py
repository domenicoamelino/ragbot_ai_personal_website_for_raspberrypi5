#!/usr/bin/env python3
import os
import json
import re
import math
from pathlib import Path
from typing import List, Dict, Any, Tuple

import chromadb
import requests

CORPUS_DIR = Path.home() / "personal_corpus"
CHROMA_DIR = Path.home() / "chroma_db"
BM25_STORE = Path.home() / "ragbot" / "bm25_store.jsonl"

COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "personal_knowledge")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

RESET_DB = os.environ.get("RESET_DB", "false").lower() in ("1", "true", "yes")

CHUNK_CHARS = int(os.environ.get("CHUNK_CHARS", "900"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "150"))

IGNORE_START = "<!-- RAG:IGNORE_START -->"
IGNORE_END = "<!-- RAG:IGNORE_END -->"


def l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def ollama_embed(text: str) -> List[float]:
    url = f"{OLLAMA_BASE_URL}/api/embeddings"
    r = requests.post(url, json={"model": EMBED_MODEL, "prompt": text}, timeout=120)
    r.raise_for_status()
    return l2_normalize(r.json()["embedding"])


def strip_ignored_blocks(md: str) -> str:
    # Remove anything between ignore markers (inclusive)
    while True:
        start = md.find(IGNORE_START)
        if start == -1:
            break
        end = md.find(IGNORE_END, start)
        if end == -1:
            # If malformed, remove from start to end of file
            md = md[:start]
            break
        md = md[:start] + md[end + len(IGNORE_END):]
    return md


def read_text_file(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() in (".md", ".markdown"):
        text = strip_ignored_blocks(text)
    return text


def chunk_text(text: str, chunk_chars: int, overlap: int) -> List[str]:
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i + chunk_chars]
        chunks.append(chunk.strip())
        i += max(1, chunk_chars - overlap)
    return [c for c in chunks if c]


def iter_corpus_files() -> List[Path]:
    paths = []
    for p in sorted(CORPUS_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".md", ".txt"):
            paths.append(p)
    return paths


def main():
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    BM25_STORE.parent.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if RESET_DB:
        # drop & recreate collection
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    col = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    files = iter_corpus_files()
    if not files:
        print(f"No .md/.txt files found in {CORPUS_DIR}")
        return

    # Reset BM25 store
    if RESET_DB and BM25_STORE.exists():
        BM25_STORE.unlink()

    total_chunks = 0
    with BM25_STORE.open("a", encoding="utf-8") as out:
        for f in files:
            raw = read_text_file(f)
            chunks = chunk_text(raw, CHUNK_CHARS, CHUNK_OVERLAP)
            for idx, ch in enumerate(chunks):
                chunk_id = f"{f.name}::chunk::{idx}"
                meta = {
                    "source": f.name,
                    "path": str(f),
                    "chunk": idx,
                }

                emb = ollama_embed(ch)
                col.upsert(
                    ids=[chunk_id],
                    documents=[ch],
                    metadatas=[meta],
                    embeddings=[emb],
                )

                out.write(json.dumps({
                    "id": chunk_id,
                    "text": ch,
                    "meta": meta,
                }, ensure_ascii=False) + "\n")

                total_chunks += 1

    print(f"Indexed {len(files)} files, {total_chunks} chunks.")
    print(f"Chroma: {CHROMA_DIR}")
    print(f"BM25 store: {BM25_STORE}")


if __name__ == "__main__":
    main()
