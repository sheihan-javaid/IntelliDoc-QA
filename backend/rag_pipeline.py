import os
import logging
from dotenv import load_dotenv
from typing import Optional

from pdf_loader import load_pdf, chunk_text
from embeddings import EmbeddingModel
from vector_store import VectorStoreClient
from retrieval import Retriever
from generator import RAGGenerator

load_dotenv()  # loads HF_TOKEN, ENDEE_API_KEY, etc.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline using Endee Cloud + HuggingFace.

    Responsibilities:
      - Ingest  : Load PDF → chunk → embed → store in Endee
      - Retrieve: Embed query → search Endee → return top-k chunks
      - Generate: Build grounded prompt → call HuggingFace → return answer
    """

    def __init__(
        self,
        collection: str = "default",
        embedding_model_name: str = "all-MiniLM-L6-v2",
        llm_model: str = "mistralai/Mixtral-8x7B-Instruct-v0.1",
        top_k: int = 5,
        score_threshold: Optional[float] = 0.5,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        max_context_chunks: int = 5,
        batch_size: int = 64,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        endee_url: Optional[str] = None,
    ):
        """
        Args:
            collection: Vector store collection name.
            embedding_model_name: SentenceTransformer model for embeddings.
            llm_model: HuggingFace model for answer generation.
            top_k: Number of chunks to retrieve.
            score_threshold: Minimum similarity score for retrieval.
            temperature: LLM temperature.
            max_tokens: Max LLM tokens.
            max_context_chunks: Max chunks in prompt.
            batch_size: Batch size for embeddings.
            chunk_size: Characters per text chunk.
            chunk_overlap: Overlap between chunks.
            endee_url: Endee Cloud API endpoint (overrides env).
        """
        self.collection = collection
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Embedding model
        self.embedding_model = EmbeddingModel(
            model_name=embedding_model_name,
            batch_size=batch_size
        )

        # Endee vector store client
        self.store = VectorStoreClient(
            base_url=ende_url or os.getenv("ENDEE_URL")
        )

        # Retriever
        self.retriever = Retriever(
            embedding_model=self.embedding_model,
            store_client=self.store,
            collection=collection,
            top_k=top_k,
            score_threshold=score_threshold
        )

        # Generator
        self.generator = RAGGenerator(
            retriever=self.retriever,
            model=llm_model,
            temperature=temperature,
            max_tokens=max_tokens,
            max_context_chunks=max_context_chunks
        )

        logger.info(
            "RAGPipeline initialized (collection='%s', embed='%s', llm='%s')",
            collection, embedding_model_name, llm_model
        )

    # ------------------------------------------------------------------ #
    # Ingest PDFs into Endee                                              #
    # ------------------------------------------------------------------ #
    def ingest(self, file_path: str, metadata: Optional[dict] = None, create_collection: bool = True) -> dict:
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        source = os.path.basename(file_path)
        logger.info("Ingesting '%s' into collection '%s'", source, self.collection)

        text = load_pdf(file_path)
        chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        logger.info("'%s' → %d chunks.", source, len(chunks))

        if not chunks:
            raise ValueError(f"No text extracted from '{file_path}'")

        # Embed chunks
        records = self.embedding_model.embed_chunks(chunks, source=source)

        # Merge metadata
        if metadata:
            for record in records:
                record["metadata"].update(metadata)

        # Create collection if needed
        if create_collection:
            try:
                self.store.create_collection(
                    self.collection,
                    vector_dim=self.embedding_model.embedding_dim
                )
            except Exception:
                logger.warning("Collection '%s' may already exist.", self.collection)

        # Store embeddings in Endee
        self.store.store_embeddings(
            vectors=[r["vector"] for r in records],
            texts=[r["text"] for r in records],
            metadata=[r["metadata"] for r in records],
            collection=self.collection
        )

        result = {
            "file": source,
            "chunks": len(chunks),
            "stored": len(records),
            "collection": self.collection
        }
        logger.info("Ingest complete: %s", result)
        return result

    # ------------------------------------------------------------------ #
    # Ask a question                                                       #
    # ------------------------------------------------------------------ #
    def ask(self, query: str, top_k: Optional[int] = None, filters: Optional[dict] = None) -> dict:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        logger.info("Question: '%s'", query[:80])
        result = self.generator.generate(query, top_k=top_k, filters=filters)
        logger.info("Answer  : '%s'", result["answer"][:80])
        return result

    def ask_stream(self, query: str, top_k: Optional[int] = None, filters: Optional[dict] = None):
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        yield from self.generator.stream(query, top_k=top_k, filters=filters)

    # ------------------------------------------------------------------ #
    # Utilities                                                            #
    # ------------------------------------------------------------------ #
    def health_check(self) -> dict:
        status = {"vector_store": self.store.health_check()}
        logger.info("Health check: %s", status)
        return status

    def reset_collection(self):
        logger.warning("Resetting collection '%s'", self.collection)
        try:
            self.store.delete_collection(self.collection)
        except Exception:
            logger.warning("Could not delete collection (may not exist)")
        self.store.create_collection(self.collection, vector_dim=self.embedding_model.embedding_dim)
        logger.info("Collection '%s' recreated.", self.collection)

    # Context manager
    def close(self):
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __repr__(self):
        return f"RAGPipeline(collection='{self.collection}', embed='{self.embedding_model.model_name}', llm='{self.generator.model}', top_k={self.retriever.top_k})"


# ------------------------------------------------------------------ #
# CLI Test                                                                #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    import sys

    PDF_PATH = sys.argv[1] if len(sys.argv) > 1 else "sample.pdf"
    COLLECTION = "rag_demo"

    with RAGPipeline(collection=COLLECTION) as pipeline:
        print("Health:", pipeline.health_check())
        print(repr(pipeline))
        print("=" * 60)

        print(f"Ingesting '{PDF_PATH}'...")
        result = pipeline.ingest(PDF_PATH)
        print("Ingest result:", result)
        print("-" * 60)

        questions = [
            "What is the main topic of this document?",
            "Summarise the key findings.",
            "What methodology was used?"
        ]

        for q in questions:
            print(f"Q: {q}")
            answer = pipeline.ask(q)
            print(f"A: {answer['answer']}")
            print(f"   Chunks used : {len(answer['contexts'])}")
            print(f"   Tokens used : {answer['usage']}")
            print()