
# 🧠 Personal RAG AI — Raspberry Pi Edition

A self-hosted Retrieval-Augmented Generation (RAG) system running on a Raspberry Pi that answers questions about my background, research, and professional experience using my own knowledge base.

This project demonstrates how to build a lightweight, private AI assistant powered by:

- 🧩 ChromaDB (vector database)
- 🧠 Ollama (local LLM inference)
- 🔎 Hybrid retrieval (embeddings + keyword search)
- ⚡ FastAPI backend
- 🍓 Raspberry Pi 5 (8GB)

---

## 🚀 Architecture Overview

Frontend (Next.js / JS chatbot)  
⬇  
FastAPI server (`server.py`)  
⬇  
Hybrid retrieval:
- Vector search (ChromaDB + embeddings)
- BM25 keyword search  
⬇  
LLM generation (Qwen / Llama via Ollama)  
⬆  
Answer returned to frontend

---

## 📂 Project Structure

```
ragbot/
│
├── server.py          # FastAPI API server
├── index.py           # Document ingestion & indexing
├── .env               # Configuration file
├── knowledge_base/    # Markdown documents
└── chroma_db/         # Vector database (auto-generated)
```

---

## 🛠 Requirements

- Raspberry Pi 5 (8GB recommended)
- Python 3.10+
- Ollama installed
- ChromaDB
- FastAPI
- rank-bm25
- python-dotenv

Install dependencies:

```bash
pip install fastapi uvicorn chromadb requests rank-bm25 python-dotenv
```

Install Ollama and pull models:

```bash
ollama pull qwen2.5:3b-instruct
ollama pull nomic-embed-text
```

---

# ⚙️ Configuration

Create a `.env` file:

```
LLM_MODEL=qwen2.5:3b-instruct
EMBED_MODEL=nomic-embed-text

VEC_TOP_N=8
BM25_TOP_N=8
KEEP_TOP_K=4

MAX_DISTANCE_FOR_ANSWER=0.70

NUM_PREDICT=140
TEMPERATURE=0.15

GEN_TIMEOUT_SEC=180
EMBED_TIMEOUT_SEC=60
```

---

# 📚 Indexing Documents (`index.py`)

The `index.py` script:

- Reads Markdown documents from your knowledge folder
- Splits them into chunks
- Creates embeddings
- Stores them in ChromaDB
- Builds a BM25 store for keyword search

Run indexing:

```bash
python index.py
```

If you want to reset:

```bash
rm -rf ~/chroma_db
python index.py
```

---

# 🌐 Running the Server (`server.py`)

Start the API:

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Chat request:

```bash
curl -X POST http://localhost:8000/chat   -H "Content-Type: application/json"   -d '{"message":"What is Domenico thesis about?"}'
```

---

# 🧩 Retrieval Strategy

The system uses hybrid retrieval:

1. Embedding similarity search (ChromaDB)
2. BM25 keyword matching
3. Optional reranking
4. Distance gating to prevent hallucination

If no strong match is found:

```
"I don't know based on my documents."
```

This guarantees factual grounding.

---

# ⚡ Performance (Raspberry Pi 5)

With optimized settings:

- Response time: ~10–15 seconds
- Memory footprint: low
- Fully offline
- No cloud dependency
- No API costs

---

# 🔐 Why This Project?

- 100% private AI
- No data leaves your device
- No monthly LLM API fees
- Educational system-level understanding of RAG
- Real-world deployment on edge hardware

---

# 🧠 Future Improvements

- Web dashboard for unanswered questions
- Better reranker model
- Lightweight fine-tuned model
- Streaming responses
- Frontend integration improvements
- Logging and analytics

---

# 📜 License

MIT License

---

# 👋 Author

Domenico Amelino  
Computer Engineer | AI Enthusiast | Embedded & Systems Architect  
