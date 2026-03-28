import logging
from embeddings import EmbeddingModel
from vector_store import VectorStoreClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieves relevant text chunks from a vector store for a given query.
    Wraps EmbeddingModel and VectorStoreClient into a single retrieval interface.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        store_client: VectorStoreClient | None = None,
        top_k: int = 5,
        score_threshold: float | None = None,
    ):
        self.model = embedding_model or EmbeddingModel()
        self.store = store_client or VectorStoreClient()
        self.top_k = top_k
        self.score_threshold = score_threshold

    # ------------------------------------------------------------------ #
    #  Core Retrieval                                                    #
    # ------------------------------------------------------------------ #
    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
    ) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        k = top_k or self.top_k
        logger.info("Retrieving top-%d results for query: '%s'", k, query[:80])

        # Step 1 — embed query
        try:
            query_vector = self.model.get_single_embedding(query)
        except Exception as e:
            logger.error("Failed to embed query: %s", e)
            raise

        # Step 2 — search vector store
        try:
            raw_texts = self.store.search(query_vector=query_vector, top_k=k)
        except Exception as e:
            logger.error("Vector store search failed: %s", e)
            raise

        # Step 3 — apply optional filters
        if filters:
            filtered = []
            for t in raw_texts:
                meta = {}  # in Endee, metadata is embedded in 'meta', currently only text
                keep = True
                for key, val in filters.items():
                    if meta.get(key) != val:
                        keep = False
                        break
                if keep:
                    filtered.append(t)
            raw_texts = filtered

        # Step 4 — wrap into dict with score (dummy 1.0)
        results = [{"text": t, "score": 1.0, "metadata": {"text": t}} for t in raw_texts]

        # Step 5 — filter by score_threshold
        if self.score_threshold is not None:
            before = len(results)
            results = [r for r in results if r["score"] >= self.score_threshold]
            logger.info(
                "Score filter (>= %.2f): %d/%d results kept.",
                self.score_threshold, len(results), before
            )

        logger.info("Retrieved %d chunks.", len(results))
        return results

    def retrieve_texts(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
    ) -> list[str]:
        results = self.retrieve(query, top_k=top_k, filters=filters)
        return [r["text"] for r in results]

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[tuple[str, float]]:
        results = self.retrieve(query, top_k=top_k)
        return [(r["text"], r["score"]) for r in results]

    # ------------------------------------------------------------------ #
    #  Context Manager Support                                           #
    # ------------------------------------------------------------------ #
    def close(self):
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __repr__(self) -> str:
        return (
            f"Retriever(top_k={self.top_k}, "
            f"score_threshold={self.score_threshold}, "
            f"model={self.model.model_name!r})"
        )


# ------------------------------------------------------------------ #
#  Quick Test / CLI Entry Point                                       #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    retriever = Retriever(top_k=3, score_threshold=0.5)
    print(repr(retriever))

    sample_queries = [
        "What is retrieval-augmented generation?",
        "Explain vector embeddings",
    ]

    for q in sample_queries:
        print(f"\nQuery: {q}")
        texts = retriever.retrieve_texts(q)
        for i, t in enumerate(texts):
            print(f"  [{i}] {t[:80]}...")