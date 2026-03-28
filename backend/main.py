import os
import io
import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
from endee import Endee

import spacy

try:
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    nlp.add_pipe("sentencizer")
except OSError:
    raise RuntimeError(
        "spaCy model not found. Run: python -m spacy download en_core_web_sm"
    )

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
ENDEE_API_KEY = os.getenv("ENDEE_API_KEY")
if not ENDEE_API_KEY:
    logger.error("❌ ENDEE_API_KEY missing")

app = FastAPI(title="IntelliDoc QA API", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedder = SentenceTransformer("all-MiniLM-L6-v2")
embedding_dim = 384

endee_client = None
index = None
INDEX_NAME = "rag_index"

try:
    if ENDEE_API_KEY:
        endee_client = Endee(token=ENDEE_API_KEY)
        logger.info("✅ Endee client initialized")
        try:
            index = endee_client.get_index(INDEX_NAME)
            logger.info(f"✅ Loaded existing Endee index '{INDEX_NAME}'")
        except Exception:
            logger.warning(f"⚠️ Index '{INDEX_NAME}' not found. Creating new one...")
            endee_client.create_index(
                name=INDEX_NAME,
                dimension=embedding_dim,
                space_type="cosine",
                precision="int8",
            )
            index = endee_client.get_index(INDEX_NAME)
            logger.info(f"✅ Created new Endee index '{INDEX_NAME}'")
    else:
        logger.error("❌ Cannot initialize Endee without API key")
except Exception as e:
    logger.error(f"❌ Endee initialization failed: {e}")

class QueryRequest(BaseModel):
    q: str
    top_k: Optional[int] = 3

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    source_count: int

class IngestResponse(BaseModel):
    status: str
    file: str
    chunks: int

def extract_pdf_text(file: UploadFile) -> str:
    try:
        contents = file.file.read()
        reader = PdfReader(io.BytesIO(contents))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return text
    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        raise
    finally:
        file.file.seek(0)

def chunk_text(
    text: str, chunk_size: int = 500, chunk_overlap: int = 100
) -> List[str]:
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        start = end - chunk_overlap if end < len(text) else end
    return chunks

def extract_key_points(contexts: List[str], max_points: int = 5) -> List[str]:
    combined = " ".join(contexts)
    if len(combined) > nlp.max_length:
        combined = combined[: nlp.max_length]

    doc = nlp(combined)
    points = [
        sent.text.strip()
        for sent in doc.sents
        if len(sent.text.strip()) > 40
    ][:max_points]
    return points

def build_summary(contexts: List[str], max_chars: int = 800) -> str:
    raw = " ".join(contexts)
    if len(raw) <= max_chars:
        return raw
    truncated = raw[:max_chars]
    last_period = truncated.rfind(".")
    return truncated[: last_period + 1] if last_period != -1 else truncated

def format_answer(
    summary: str, key_points: List[str], source_names: List[str]
) -> str:
    summary_block = summary.strip()

    if key_points:
        findings_block = "\n".join(f"- {kp.strip()}" for kp in key_points)
    else:
        findings_block = "_No distinct key points could be extracted._"

    if source_names:
        sources_block = "\n".join(f"- `{s}`" for s in source_names)
    else:
        sources_block = "_No sources found._"

    return (
        f"### 📄 Summary\n\n"
        f"{summary_block}\n\n"
        f"---\n\n"
        f"### 🔍 Key Findings\n\n"
        f"{findings_block}\n\n"
        f"---\n\n"
        f"### 📁 Sources\n\n"
        f"{sources_block}"
    )

@app.get("/health")
def health():
    return {
        "status": "ok",
        "endee_initialized": index is not None,
        "index_name": INDEX_NAME,
        "precision": "int8",
    }

@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    if index is None:
        raise HTTPException(500, "Endee index not ready")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    text = extract_pdf_text(file)
    if not text.strip():
        raise HTTPException(400, "No text extracted from PDF")

    chunks = chunk_text(text)
    vectors = embedder.encode(chunks, show_progress_bar=False)
    records = [
        {
            "id": f"{file.filename}_{i}",
            "vector": vector.tolist(),
            "meta": {"text": chunk, "source": file.filename},
        }
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]
    index.upsert(records)
    logger.info(f"✅ Ingested '{file.filename}' → {len(chunks)} chunks")
    return {"status": "success", "file": file.filename, "chunks": len(chunks)}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if index is None:
        raise HTTPException(500, "Endee index not ready")

    query_text = req.q.strip()
    if not query_text:
        raise HTTPException(400, "Empty query")

    query_vec = embedder.encode([query_text], show_progress_bar=False)[0].tolist()
    results = index.query(vector=query_vec, top_k=req.top_k)

    contexts = [
        r["meta"]["text"]
        for r in results
        if "meta" in r and "text" in r["meta"]
    ]

    if not contexts:
        answer = (
            "### ⚠️ No Results Found\n\n"
            "No relevant information was found in the uploaded documents.\n\n"
            "_Try uploading more documents or rephrasing your question._"
        )
        return QueryResponse(answer=answer, sources=[], source_count=0)

    summary      = build_summary(contexts)
    key_points   = extract_key_points(contexts)
    source_names = list(
        dict.fromkeys(
            r["meta"].get("source", "Unknown")
            for r in results
            if "meta" in r
        )
    )

    answer = format_answer(summary, key_points, source_names)

    return QueryResponse(
        answer=answer,
        sources=source_names,
        source_count=len(contexts),
    )

@app.get("/")
def root():
    return {
        "message": "🚀 IntelliDoc QA API Running",
        "version": "3.0.0",
        "status": "ready",
        "endpoints": ["/health", "/ingest", "/query", "/"],
        "config": {
            "index_name": INDEX_NAME,
            "embedding_model": "all-MiniLM-L6-v2",
            "precision": "int8",
        },
    }