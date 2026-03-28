import os
import logging
from openai import OpenAI, APIError, APITimeoutError, RateLimitError
from retrieval import Retriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise question-answering assistant.
Answer the user's question using ONLY the context provided below.
If the answer cannot be found in the context, say:
"I don't have enough information to answer that."
Do not speculate or use outside knowledge."""


class RAGGenerator:

    def __init__(
        self,
        retriever: Retriever | None = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        max_context_chunks: int = 5,
    ):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY is not set.")

        self.client = OpenAI(api_key=api_key)
        self.retriever = retriever or Retriever()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_context_chunks = max_context_chunks

        logger.info(
            "RAGGenerator ready (model=%s, temp=%.1f, max_tokens=%d).",
            self.model, self.temperature, self.max_tokens
        )

    def _build_prompt(self, query: str, contexts: list[str]) -> str:
        capped = contexts[:self.max_context_chunks]
        context_block = "\n\n".join(f"[{i+1}] {chunk.strip()}" for i, chunk in enumerate(capped) if chunk.strip())
        return f"Context:\n{context_block}\n\nQuestion: {query.strip()}\n\nAnswer:"

    def generate(self, query: str, filters: dict | None = None, top_k: int | None = None) -> dict:
        if not query.strip():
            raise ValueError("Query must not be empty.")

        logger.info("Generating answer for query: '%s'", query[:80])

        contexts = self.retriever.retrieve_texts(query, top_k=top_k, filters=filters)
        if not contexts:
            logger.warning("No context retrieved.")
            return {"answer": "I don't have enough information to answer that.",
                    "contexts": [], "model": self.model, "usage": {}}

        prompt = self._build_prompt(query, contexts)
        logger.debug("Prompt (first 300 chars): %s", prompt[:300])

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt}
                ]
            )
        except (RateLimitError, APITimeoutError, APIError) as e:
            logger.error("OpenAI API error: %s", e)
            raise

        answer = response.choices[0].message.content.strip()
        usage = getattr(response, "usage", {})

        return {"answer": answer, "contexts": contexts[:self.max_context_chunks], "model": self.model, "usage": usage}

    def stream(self, query: str, filters: dict | None = None, top_k: int | None = None):
        if not query.strip():
            raise ValueError("Query must not be empty.")

        contexts = self.retriever.retrieve_texts(query, top_k=top_k, filters=filters)
        if not contexts:
            yield "I don't have enough information to answer that."
            return

        prompt = self._build_prompt(query, contexts)

        try:
            with self.client.chat.completions.stream(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt}
                ]
            ) as stream:
                for event in stream:
                    delta = getattr(event.choices[0].delta, "content", None)
                    if delta:
                        yield delta
        except (RateLimitError, APITimeoutError, APIError) as e:
            logger.error("Streaming failed: %s", e)
            raise

    def close(self):
        self.retriever.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __repr__(self):
        return f"RAGGenerator(model='{self.model}', temperature={self.temperature}, max_tokens={self.max_tokens}, max_context_chunks={self.max_context_chunks})"


if __name__ == "__main__":
    rag = RAGGenerator(max_context_chunks=3)
    print(repr(rag))

    queries = [
        "What is retrieval-augmented generation?",
        "Explain cosine similarity.",
    ]

    for q in queries:
        print(f"\nQuery: {q}")
        result = rag.generate(q)
        print(f"Answer : {result['answer']}")
        print(f"Chunks : {len(result['contexts'])}")