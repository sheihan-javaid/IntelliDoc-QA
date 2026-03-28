import os
import logging
from typing import List, Dict, Optional
from dotenv import load_dotenv
from endee import Endee

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()


class VectorStoreClient:

    def __init__(self, index_name: Optional[str] = None, dimension: int = 384):
        self.api_key = os.getenv("ENDEE_API_KEY")
        if not self.api_key:
            raise ValueError("❌ ENDEE_API_KEY missing in .env")

        self.client = Endee(token=self.api_key)
        
        if index_name:
            self.index_name = index_name.replace('-', '_')
        else:
            self.index_name = "rag_index"
        
        self.dimension = dimension

        self.index = self._init_index()

    def _init_index(self):
        try:
            index = self.client.get_index(self.index_name)
            logger.info("✅ Loaded existing index '%s'", self.index_name)
            return index
        except Exception:
            logger.warning("⚠️ Index '%s' not found, creating new one...", self.index_name)
            try:
                self.client.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    space_type="cosine"
                )
                logger.info("✅ Created new index '%s'", self.index_name)
                return self.client.get_index(self.index_name)
            except Exception as create_error:
                logger.error(f"❌ Failed to create index: {create_error}")
                raise

    def health_check(self) -> bool:
        try:
            _ = self.client.list_indexes()
            logger.info("✅ Endee connection OK")
            return True
        except Exception as e:
            logger.error(f"❌ Endee connection failed: {e}")
            return False

    def store_embeddings(
        self,
        vectors: List[List[float]],
        texts: List[str],
        metadata: Optional[List[Dict]] = None
    ):
        if len(vectors) != len(texts):
            raise ValueError("Vectors and texts length mismatch")

        metadata = metadata or [{} for _ in range(len(texts))]

        data = []
        for i, (vec, txt, meta) in enumerate(zip(vectors, texts, metadata)):
            data.append({
                "id": f"doc_{i}",
                "vector": vec,
                "metadata": {"text": txt, **meta}
            })

        try:
            if hasattr(self.index, 'upsert'):
                self.index.upsert(data)
            else:
                self.index.insert(data)
            logger.info(f"✅ Stored {len(data)} vectors in '{self.index_name}'")
        except Exception as e:
            logger.error(f"❌ Upsert failed: {e}")
            raise

    def search(self, query_vector: List[float], top_k: int = 5) -> List[str]:
        try:
            results = self.index.query(
                vector=query_vector, 
                top_k=top_k
            )
            
            contexts = []
            for r in results:
                if "metadata" in r and "text" in r["metadata"]:
                    contexts.append(r["metadata"]["text"])
                elif "meta" in r and "text" in r["meta"]:
                    contexts.append(r["meta"]["text"])
                elif "text" in r:
                    contexts.append(r["text"])
            
            logger.info(f"✅ Retrieved {len(contexts)} results from '{self.index_name}'")
            return contexts
        except Exception as e:
            logger.error(f"❌ Search failed: {e}")
            raise

    def delete_index(self):
        try:
            self.client.delete_index(self.index_name)
            logger.info(f"🗑️ Index '{self.index_name}' deleted")
        except Exception as e:
            logger.error(f"Delete failed: {e}")

    def close(self):
        try:
            self.client = None
            self.index = None
            logger.info("🛑 Endee client closed")
        except Exception as e:
            logger.error(f"Close failed: {e}")