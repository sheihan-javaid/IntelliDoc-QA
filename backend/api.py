import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag_pipeline import RAGPipeline

load_dotenv()

# ------------------------------------------------------------------ #
#  Logging                                                             #
# ------------------------------------------------------------------ #

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  Request / Response Models                                           #
# ------------------------------------------------------------------ #

class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's question"
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to retrieve from the vector store"
    )
    filters: dict | None = Field(
        default=None,
        description="Optional metadata filters (e.g. {'source': 'report.pdf'})"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "What is retrieval-augmented generation?",
                "top_k": 5,
                "filters": {"source": "report.pdf"}
            }
        }
    }


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Generated answer grounded in retrieved context")
    sources: list[str] = Field(..., description="Text chunks used to generate the answer")
    model: str = Field(..., description="LLM model used for generation")
    usage: dict[str, Any] = Field(..., description="Token usage from the OpenAI API")
    latency_ms: float = Field(..., description="Total request latency in milliseconds")


class IngestRequest(BaseModel):
    file_path: str = Field(
        ...,
        description="Absolute path to a PDF file on the server"
    )
    metadata: dict | None = Field(
        default=None,
        description="Extra metadata attached to every chunk (e.g. author, year)"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "file_path": "/data/report.pdf",
                "metadata": {"author": "Alice", "year": 2024}
            }
        }
    }


class IngestResponse(BaseModel):
    file: str = Field(..., description="Source filename")
    chunks: int = Field(..., description="Number of text chunks created")
    stored: int = Field(..., description="Number of vectors stored")
    collection: str = Field(..., description="Target collection in the vector store")


class IngestManyRequest(BaseModel):
    file_paths: list[str] = Field(
        ...,
        min_length=1,
        description="List of absolute PDF paths to ingest"
    )
    metadata: dict | None = Field(
        default=None,
        description="Shared metadata applied to all files"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "file_paths": ["/data/doc1.pdf", "/data/doc2.pdf"],
                "metadata": {"project": "Q3 Review"}
            }
        }
    }


class IngestManyResponse(BaseModel):
    results: list[dict] = Field(..., description="Per-file ingest result or error")
    total: int
    succeeded: int
    failed: int


class HealthResponse(BaseModel):
    status: str = Field(..., description="'ok' or 'degraded'")
    vector_store: bool = Field(..., description="Whether the vector store is reachable")
    collection: str = Field(..., description="Active collection name")
    uptime_seconds: float = Field(..., description="Seconds since the API started")


class ResetResponse(BaseModel):
    status: str
    message: str
    collection: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
    status_code: int


# ------------------------------------------------------------------ #
#  Pipeline — single shared instance                                   #
# ------------------------------------------------------------------ #

pipeline: RAGPipeline | None = None
startup_time: float = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the RAGPipeline once at startup; close it cleanly on shutdown."""
    global pipeline, startup_time

    logger.info("Starting up — initialising RAGPipeline...")
    try:
        pipeline = RAGPipeline(
            collection=os.getenv("RAG_COLLECTION", "default"),
            embedding_model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            top_k=int(os.getenv("TOP_K", "5")),
            score_threshold=float(os.getenv("SCORE_THRESHOLD", "0.5")),
            temperature=float(os.getenv("TEMPERATURE", "0.2")),
            max_tokens=int(os.getenv("MAX_TOKENS", "1024")),
            max_context_chunks=int(os.getenv("MAX_CONTEXT_CHUNKS", "5")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
            vector_store_url=os.getenv("VECTOR_STORE_URL"),
        )
        startup_time = time.time()
        logger.info("RAGPipeline ready. Collection: '%s'", pipeline.collection)
    except Exception as e:
        logger.critical("Failed to initialise RAGPipeline: %s", e)
        raise

    yield

    logger.info("Shutting down — closing pipeline...")
    if pipeline:
        pipeline.close()
    logger.info("Shutdown complete.")


# ------------------------------------------------------------------ #
#  App                                                                 #
# ------------------------------------------------------------------ #

app = FastAPI(
    title="RAG API",
    description=(
        "Production-ready Retrieval-Augmented Generation API.\n\n"
        "**Endpoints:**\n"
        "- `POST /ingest` — load a PDF into the vector store\n"
        "- `POST /ingest/many` — bulk ingest multiple PDFs\n"
        "- `POST /query` — ask a question, get a grounded answer\n"
        "- `POST /query/stream` — same, but streamed token by token\n"
        "- `GET  /health` — check API and vector store status\n"
        "- `DELETE /collection/reset` — wipe and recreate the collection\n"
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ #
#  Middleware — request logging + latency header                       #
# ------------------------------------------------------------------ #

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    logger.info("→ %s %s", request.method, request.url.path)
    response = await call_next(request)
    latency = (time.time() - start) * 1000
    response.headers["X-Latency-Ms"] = f"{latency:.1f}"
    logger.info(
        "← %s %s  %d  %.1fms",
        request.method, request.url.path, response.status_code, latency
    )
    return response


# ------------------------------------------------------------------ #
#  Global Exception Handler                                            #
# ------------------------------------------------------------------ #

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="InternalServerError",
            detail=str(exc),
            status_code=500
        ).model_dump()
    )


# ------------------------------------------------------------------ #
#  Utility Routes                                                      #
# ------------------------------------------------------------------ #

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Utility"],
    summary="Health check"
)
def health():
    """
    Returns the API status and whether the vector store is reachable.
    Use this to verify the service is up before sending queries.
    """
    checks = pipeline.health_check()
    return HealthResponse(
        status="ok" if checks["vector_store"] else "degraded",
        vector_store=checks["vector_store"],
        collection=pipeline.collection,
        uptime_seconds=round(time.time() - startup_time, 1)
    )


@app.delete(
    "/collection/reset",
    response_model=ResetResponse,
    tags=["Utility"],
    summary="Reset collection"
)
def reset_collection():
    """
    **WARNING:** Deletes all stored vectors and recreates the collection.
    Only use this to start fresh — all ingested documents will be lost.
    """
    logger.warning("DELETE /collection/reset — wiping collection '%s'.", pipeline.collection)
    try:
        pipeline.reset_collection()
    except Exception as e:
        logger.error("Reset failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Reset failed: {e}"
        )
    return ResetResponse(
        status="ok",
        message="Collection wiped and recreated successfully.",
        collection=pipeline.collection
    )


# ------------------------------------------------------------------ #
#  Ingest Routes                                                       #
# ------------------------------------------------------------------ #

@app.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Ingest"],
    summary="Ingest a single PDF"
)
def ingest(request: IngestRequest):
    """
    Load a PDF from the server filesystem, chunk it, embed it,
    and store it in the vector store.

    The document is immediately available for querying after this call.
    """
    logger.info("POST /ingest — '%s'", request.file_path)
    try:
        result = pipeline.ingest(
            file_path=request.file_path,
            metadata=request.metadata
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e)
        )
    except Exception as e:
        logger.error("Ingest failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingest failed: {e}"
        )

    return IngestResponse(**result)


@app.post(
    "/ingest/many",
    response_model=IngestManyResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Ingest"],
    summary="Ingest multiple PDFs"
)
def ingest_many(request: IngestManyRequest):
    """
    Ingest a list of PDFs in sequence.
    Files that fail are recorded with an `error` key and skipped —
    the remaining files are still processed.
    """
    logger.info("POST /ingest/many — %d files", len(request.file_paths))
    try:
        results = pipeline.ingest_many(
            file_paths=request.file_paths,
            metadata=request.metadata
        )
    except Exception as e:
        logger.error("Bulk ingest failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Bulk ingest failed: {e}"
        )

    succeeded = sum(1 for r in results if "error" not in r)
    failed    = len(results) - succeeded

    return IngestManyResponse(
        results=results,
        total=len(results),
        succeeded=succeeded,
        failed=failed
    )


# ------------------------------------------------------------------ #
#  Query Routes                                                        #
# ------------------------------------------------------------------ #

@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["RAG"],
    summary="Ask a question (blocking)"
)
def query(request: QueryRequest):
    """
    Embed the query, retrieve the most relevant chunks from the vector
    store, and generate a grounded answer using the configured LLM.

    The answer is based **only** on retrieved context — the model will
    say so if it cannot find the answer.
    """
    logger.info("POST /query — '%s'", request.query[:80])
    start = time.time()

    try:
        result = pipeline.ask(
            query=request.query,
            top_k=request.top_k,
            filters=request.filters
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e)
        )
    except Exception as e:
        logger.error("Query failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {e}"
        )

    return QueryResponse(
        answer=result["answer"],
        sources=result["contexts"],
        model=result["model"],
        usage=result["usage"],
        latency_ms=round((time.time() - start) * 1000, 1)
    )


@app.post(
    "/query/stream",
    tags=["RAG"],
    summary="Ask a question (streaming)",
    response_description="Plain-text token stream"
)
def query_stream(request: QueryRequest):
    """
    Streaming variant of `/query`.

    Returns tokens progressively as they are generated — ideal for
    chat UIs. Consume with `EventSource` (SSE) or `fetch` with
    `ReadableStream` on the client side.

    Errors mid-stream are prefixed with `[ERROR]`.
    """
    logger.info("POST /query/stream — '%s'", request.query[:80])

    def token_generator():
        try:
            yield from pipeline.ask_stream(
                query=request.query,
                top_k=request.top_k,
                filters=request.filters
            )
        except ValueError as e:
            logger.warning("Stream validation error: %s", e)
            yield f"[ERROR] {e}"
        except Exception as e:
            logger.error("Stream failed: %s", e)
            yield f"[ERROR] Generation failed: {e}"

    return StreamingResponse(
        token_generator(),
        media_type="text/plain",
        headers={"X-Content-Type-Options": "nosniff"}
    )


# ------------------------------------------------------------------ #
#  Entry Point                                                         #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8080")),
        reload=os.getenv("ENV", "production") == "development",
        log_level="info",
        access_log=True
    )