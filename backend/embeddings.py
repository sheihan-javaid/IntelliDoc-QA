import logging
import os
from typing import List, Optional, Dict, Any

import torch
from huggingface_hub import login
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_hf_token = os.getenv("HF_TOKEN")
if _hf_token:
    try:
        login(token=_hf_token)
        logger.info("✅ HuggingFace login successful.")
    except Exception as e:
        logger.warning(f"⚠️ HF login failed: {e}")
else:
    logger.info("HF_TOKEN not set — using public models.")


class EmbeddingModel:

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
        device: Optional[str] = None,
        cache_folder: Optional[str] = None
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_folder = cache_folder or os.path.expanduser("~/.cache/huggingface")

        logger.info(f"Loading embedding model '{model_name}' on {self.device}")

        try:
            self.model = SentenceTransformer(
                model_name, 
                device=self.device,
                cache_folder=self.cache_folder
            )
            self._dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"✅ Model loaded (dim={self._dim})")
        except Exception as e:
            logger.error(f"❌ Model load failed: {e}")
            raise

    def get_embeddings(
        self,
        texts: List[str],
        normalize: bool = True,
        show_progress: bool = None
    ) -> List[Optional[List[float]]]:

        if not texts:
            raise ValueError("Input list is empty.")

        valid = [(i, t) for i, t in enumerate(texts) if t.strip()]
        if not valid:
            raise ValueError("All inputs are empty.")

        indices, clean_texts = zip(*valid)
        
        if show_progress is None:
            show_progress = len(clean_texts) > 500

        try:
            embeddings = self.model.encode(
                list(clean_texts),
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=show_progress
            )
        except Exception as e:
            logger.error(f"❌ Encoding failed: {e}")
            raise

        result: List[Optional[List[float]]] = [None] * len(texts)
        for idx, emb in zip(indices, embeddings):
            result[idx] = emb.tolist()

        return result

    def get_single_embedding(
        self,
        text: str,
        normalize: bool = True
    ) -> List[float]:

        if not text or not text.strip():
            raise ValueError("Empty input text.")

        return self.get_embeddings([text], normalize=normalize)[0]

    def embed_chunks(
        self,
        chunks: List[str],
        source: str = "unknown",
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[dict]:

        if not chunks:
            raise ValueError("chunks list is empty.")

        embeddings = self.get_embeddings(chunks)

        records = []
        for i, (chunk, vector) in enumerate(zip(chunks, embeddings)):
            if vector is None:
                logger.warning(f"Failed to embed chunk {i} from {source}")
                continue

            meta = {
                "text": chunk,
                "source": source,
                "chunk_index": i,
                "chunk_count": len(chunks)
            }
            
            if metadata:
                meta.update(metadata)

            records.append({
                "id": f"{source}_{i}",
                "vector": vector,
                "meta": meta
            })

        logger.info(f"✅ Embedded {len(records)}/{len(chunks)} chunks from {source}")
        return records

    def embed_queries(self, queries: List[str]) -> List[List[float]]:
        embeddings = self.get_embeddings(queries, normalize=True, show_progress=False)
        return [emb for emb in embeddings if emb is not None]

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def __repr__(self):
        return (
            f"EmbeddingModel(model={self.model_name}, "
            f"dim={self.embedding_dim}, device={self.device})"
        )

_embedding_instance: Optional[EmbeddingModel] = None


def get_embedding_model() -> EmbeddingModel:
    global _embedding_instance

    if _embedding_instance is None:
        _embedding_instance = EmbeddingModel()

    return _embedding_instance