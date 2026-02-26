#!/usr/bin/env python3

import os
import re
import json
import math
import time
import smtplib
from collections import deque
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from email.message import EmailMessage
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
import requests
import chromadb


# =========================
# LOAD ENV FILE
# =========================

load_dotenv(dotenv_path=Path(__file__).parent / ".env")


# =========================
# CONFIGURATION
# =========================

CHROMA_DIR = Path.home() / "chroma_db"
BM25_STORE = Path.home() / "ragbot" / "bm25_store.jsonl"
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "personal_knowledge")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b-instruct")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

VEC_TOP_N = int(os.getenv("VEC_TOP_N", "8"))
KEEP_TOP_K = int(os.getenv("KEEP_TOP_K", "4"))
MAX_DISTANCE_FOR_ANSWER = float(os.getenv("MAX_DISTANCE_FOR_ANSWER", "0.70"))

NUM_PREDICT = int(os.getenv("NUM_PREDICT", "140"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.15"))

GEN_TIMEOUT_SEC = int(os.getenv("GEN_TIMEOUT_SEC", "180"))
EMBED_TIMEOUT_SEC = int(os.getenv("EMBED_TIMEOUT_SEC", "60"))

IDK_EXACT = "I don't know based on my documents."


# =========================
# EMAIL CONFIG
# =========================

EMAIL_ALERTS_ENABLED = os.getenv("EMAIL_ALERTS_ENABLED", "false").lower() == "true"
EMAIL_TO = os.getenv("EMAIL_TO", "")
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASS = os.getenv("SMTP_PASS", "")
SMTP_FROM = os.getenv("SMTP_FROM", SMTP_USER or "ragbot@localhost")

ALERT_COOLDOWN_SEC = int(os.getenv("ALERT_COOLDOWN_SEC", "300"))
ALERT_MAX_PER_HOUR = int(os.getenv("ALERT_MAX_PER_HOUR", "10"))

_last_alert_ts = 0.0
_alert_timestamps = deque()


# =========================
# DASHBOARD / UNANSWERED LOG
# =========================

UNANSWERED_LOG_PATH = Path(os.getenv("UNANSWERED_LOG_PATH", str(Path.home() / "ragbot" / "unanswered.jsonl")))
UNANSWERED_MAX_ROWS = int(os.getenv("UNANSWERED_MAX_ROWS", "300"))
DASHBOARD_TOKEN = os.getenv("DASHBOARD_TOKEN", "").strip()

UNANSWERED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_unanswered(question: str, client_ip: str, reason: str, extra: Optional[Dict[str, Any]] = None) -> None:
    """Append unanswered question to JSONL file. Best-effort only."""
    row = {
        "ts_utc": _now_utc_iso(),
        "client_ip": client_ip,
        "reason": reason,
        "question": question,
    }
    if extra:
        row["extra"] = extra

    try:
        with UNANSWERED_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


def read_unanswered(limit: int = 200) -> List[Dict[str, Any]]:
    """Read last N lines from JSONL. Efficient enough for small logs."""
    if not UNANSWERED_LOG_PATH.exists():
        return []
    try:
        with UNANSWERED_LOG_PATH.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        rows = []
        for line in lines[-limit:]:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
        return rows[::-1]  # newest first
    except Exception:
        return []


def _require_dashboard_token(request: Request):
    """Protect dashboard endpoints if DASHBOARD_TOKEN is set."""
    if not DASHBOARD_TOKEN:
        return
    token = request.query_params.get("token") or request.headers.get("x-dashboard-token")
    if token != DASHBOARD_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized (missing/invalid dashboard token)")


# =========================
# EMAIL HELPERS
# =========================

def can_send_alert():
    global _last_alert_ts
    now = time.time()

    if now - _last_alert_ts < ALERT_COOLDOWN_SEC:
        return False

    one_hour_ago = now - 3600
    while _alert_timestamps and _alert_timestamps[0] < one_hour_ago:
        _alert_timestamps.popleft()

    if len(_alert_timestamps) >= ALERT_MAX_PER_HOUR:
        return False

    return True


def mark_alert_sent():
    global _last_alert_ts
    now = time.time()
    _last_alert_ts = now
    _alert_timestamps.append(now)


def send_idk_email(question: str, client_ip: str, debug: Dict[str, Any], sources):
    if not EMAIL_ALERTS_ENABLED:
        return
    if not can_send_alert():
        return
    if not (EMAIL_TO and SMTP_HOST and SMTP_USER and SMTP_PASS):
        return

    try:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        msg = EmailMessage()
        msg["Subject"] = "[RAG Bot] Unanswered question"
        msg["From"] = SMTP_FROM
        msg["To"] = EMAIL_TO

        body = f"""Time: {ts}
Client IP: {client_ip}

Question:
{question}

Debug:
{json.dumps(debug, indent=2)}

Top Sources:
{json.dumps(sources[:5], indent=2)}
"""
        msg.set_content(body)

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as server:
            server.ehlo()
            server.starttls()
            server.login(SMTP_USER, SMTP_PASS)
            server.send_message(msg)

        mark_alert_sent()
    except Exception:
        pass


# =========================
# FASTAPI INIT
# =========================

app = FastAPI(title="Personal RAG Bot")


# =========================
# CHROMA
# =========================

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


# =========================
# BM25 LOAD (optional)
# =========================

def tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


BM25_DOCS = []
BM25_TOKS = []

if BM25_STORE.exists():
    with BM25_STORE.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            BM25_DOCS.append(row)
            BM25_TOKS.append(tokenize(row["text"]))

BM25 = BM25Okapi(BM25_TOKS) if BM25_TOKS else None


# =========================
# EMBEDDINGS + GENERATION
# =========================

def l2_normalize(vec):
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def ollama_embed(text):
    r = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=EMBED_TIMEOUT_SEC,
    )
    r.raise_for_status()
    return l2_normalize(r.json()["embedding"])


def ollama_generate(prompt):
    r = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": TEMPERATURE,
                "num_predict": NUM_PREDICT,
            },
        },
        timeout=GEN_TIMEOUT_SEC,
    )
    r.raise_for_status()
    return r.json().get("response", "").strip()


# =========================
# ROUTES
# =========================

class ChatRequest(BaseModel):
    message: str


@app.get("/health")
def health():
    return {
        "ok": True,
        "model": LLM_MODEL,
        "vec_top_n": VEC_TOP_N,
        "keep_top_k": KEEP_TOP_K,
        "num_predict": NUM_PREDICT,
        "dashboard_token_enabled": bool(DASHBOARD_TOKEN),
        "unanswered_log_path": str(UNANSWERED_LOG_PATH),
    }


@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    q = (req.message or "").strip()
    client_ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "unknown")

    if not q:
        return {"answer": IDK_EXACT}

    # Vector retrieval
    q_embed = ollama_embed(q)
    res = collection.query(
        query_embeddings=[q_embed],
        n_results=VEC_TOP_N,
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    best = min(dists) if dists else None

    # Gate: weak retrieval -> IDK
    if best is None or best > MAX_DISTANCE_FOR_ANSWER:
        debug = {"reason": "weak_retrieval", "best_distance": best, "threshold": MAX_DISTANCE_FOR_ANSWER}
        sources = []
        log_unanswered(question=q, client_ip=client_ip, reason="weak_retrieval", extra=debug)
        send_idk_email(q, client_ip, debug, sources)
        return {"answer": IDK_EXACT}

    # Build small context
    context = ""
    for i, doc in enumerate(docs[:KEEP_TOP_K]):
        src = metas[i].get("source") if i < len(metas) else "unknown"
        context += f"[{i+1}] ({src}) {doc}\n\n"

    prompt = f"""You answer questions about Domenico using ONLY the CONTEXT.
Rules:
- Do NOT repeat the question.
- If the answer is not clearly stated in CONTEXT, reply exactly: "{IDK_EXACT}"
- Keep it short (a few lines).
- Do not guess.

CONTEXT:
{context}

QUESTION:
{q}

RESPONSE:
"""

    answer = ollama_generate(prompt)

    if answer.strip() == IDK_EXACT:
        debug = {"reason": "llm_idk", "best_distance": best}
        sources = []
        for i in range(min(len(metas), len(dists), 6)):
            sources.append({"source": metas[i].get("source"), "distance": dists[i]})
        log_unanswered(question=q, client_ip=client_ip, reason="llm_idk", extra=debug)
        send_idk_email(q, client_ip, debug, sources)

    return {"answer": answer}


# =========================
# DASHBOARD ENDPOINTS
# =========================

@app.get("/api/unanswered")
def api_unanswered(request: Request, limit: int = 200):
    _require_dashboard_token(request)
    limit = max(1, min(limit, UNANSWERED_MAX_ROWS))
    rows = read_unanswered(limit=limit)
    return JSONResponse({"count": len(rows), "rows": rows})


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request, limit: int = 200):
    _require_dashboard_token(request)
    limit = max(1, min(limit, UNANSWERED_MAX_ROWS))
    rows = read_unanswered(limit=limit)

    # Simple HTML (no JS framework)
    html = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>RAG Bot – Unanswered Questions</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial; margin: 24px; }
    h1 { margin-bottom: 6px; }
    .meta { color: #666; margin-bottom: 16px; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 1px solid #ddd; padding: 10px; vertical-align: top; }
    th { background: #f5f5f5; text-align: left; }
    .q { white-space: pre-wrap; }
    .reason { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  </style>
</head>
<body>
  <h1>Unanswered Questions</h1>
  <div class="meta">Showing latest entries (newest first). Count: """ + str(len(rows)) + """</div>
  <table>
    <thead>
      <tr>
        <th>Time (UTC)</th>
        <th>Client IP</th>
        <th>Reason</th>
        <th>Question</th>
      </tr>
    </thead>
    <tbody>
"""

    for r in rows:
        ts = (r.get("ts_utc") or "")
        ip = (r.get("client_ip") or "")
        reason = (r.get("reason") or "")
        q = (r.get("question") or "")
        html += f"""
      <tr>
        <td>{ts}</td>
        <td>{ip}</td>
        <td class="reason">{reason}</td>
        <td class="q">{q}</td>
      </tr>
"""

    html += """
    </tbody>
  </table>
</body>
</html>
"""
    return HTMLResponse(content=html)
