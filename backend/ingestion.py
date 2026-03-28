import os
import logging
from typing import List, Dict, Optional

from pdf_loader import load_pdf, chunk_text
from embeddings import EmbeddingModel
from vector_store import VectorStoreClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


class Ingestor:
    """
    Handles ingestion of documents into a vector store:
    PDF → chunk → embed → store
    """

    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        store_client: Optional[VectorStoreClient] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model or EmbeddingModel()
        self.store = store_client or VectorStoreClient()
        
        # For collection/namespace support if needed
        self.current_collection = None

    # ------------------------------------------------------------------ #
    #  Single PDF ingestion                                              #
    # ------------------------------------------------------------------ #
    def ingest_pdf(
        self,
        file_path: str,
        collection: str = "default",
        metadata: Optional[Dict] = None,
        create_collection: bool = True,
    ) -> dict:
        """
        Ingest a single PDF into the vector store.

        Args:
            file_path: PDF path
            collection: Vector store collection/namespace (note: Endee uses index_name, not collection)
            metadata: Extra metadata for all chunks
            create_collection: Whether to create collection if it doesn't exist

        Returns:
            Dict with ingestion summary
        """
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        source = os.path.basename(file_path)
        logger.info("Ingesting '%s' into collection '%s'.", source, collection)

        # 1️⃣ Load and chunk
        text = load_pdf(file_path)
        chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        logger.info("'%s' → %d chunks created.", source, len(chunks))

        if not chunks:
            raise ValueError(f"No text extracted from '{file_path}'.")

        # 2️⃣ Generate embeddings and get records
        # Try to understand what embed_chunks returns
        records = self.embedding_model.embed_chunks(chunks, source=source)
        
        # Debug: Print the structure of first record
        if records and len(records) > 0:
            logger.info(f"Record structure: {type(records[0])}")
            logger.info(f"Record keys: {records[0].keys() if isinstance(records[0], dict) else 'Not a dict'}")
        
        # Extract vectors, texts, and metadata based on actual structure
        vectors = []
        texts = []
        metadata_list = []
        
        for record in records:
            if isinstance(record, dict):
                # Try different possible key names
                if "vector" in record:
                    vectors.append(record["vector"])
                elif "embedding" in record:
                    vectors.append(record["embedding"])
                else:
                    raise KeyError(f"Unknown vector key in record: {record.keys()}")
                
                if "text" in record:
                    texts.append(record["text"])
                elif "chunk" in record:
                    texts.append(record["chunk"])
                elif "content" in record:
                    texts.append(record["content"])
                else:
                    # If no text field, use the chunk from earlier
                    texts.append(record.get("chunk", chunks[len(texts)]))
                
                # Get metadata
                if "metadata" in record:
                    meta = record["metadata"].copy()
                elif "meta" in record:
                    meta = record["meta"].copy()
                else:
                    meta = {}
                
                # Add source if not present
                if "source" not in meta:
                    meta["source"] = source
                
                metadata_list.append(meta)
            else:
                # If record is not a dict, handle differently
                logger.warning(f"Record is not a dict: {type(record)}")
                # You'll need to adapt based on actual structure
        
        # 3️⃣ Merge extra metadata if provided
        if metadata:
            for meta in metadata_list:
                meta.update(metadata)

        # 4️⃣ Create index/collection if needed
        if create_collection and collection != "default":
            logger.info("Using index for collection '%s'", collection)
            # If collection is different from current index, recreate store
            if collection != self.store.index_name:
                self.store = VectorStoreClient(index_name=collection)
        
        # 5️⃣ Store embeddings
        try:
            self.store.store_embeddings(
                vectors=vectors,
                texts=texts,
                metadata=metadata_list
            )
        except Exception as e:
            logger.error(f"Failed to store embeddings: {e}")
            raise

        result = {
            "file": source,
            "chunks": len(chunks),
            "stored": len(vectors),
            "collection": collection,
        }
        logger.info("Ingest complete: %s", result)
        return result

    # ------------------------------------------------------------------ #
    #  Multiple PDFs ingestion                                           #
    # ------------------------------------------------------------------ #
    def ingest_many(
        self,
        file_paths: List[str],
        collection: str = "default",
        metadata: Optional[Dict] = None,
    ) -> List[dict]:
        """
        Ingest multiple PDFs in sequence.

        Args:
            file_paths: List of PDF paths
            collection: Vector store collection
            metadata: Shared metadata for all files

        Returns:
            List of ingestion summaries per file
        """
        results = []
        for i, path in enumerate(file_paths):
            logger.info("Processing file %d/%d: %s", i+1, len(file_paths), path)
            try:
                result = self.ingest_pdf(
                    file_path=path,
                    collection=collection,
                    metadata=metadata,
                    create_collection=(i == 0),  # create collection only for first file
                )
                results.append(result)
            except Exception as e:
                logger.error("Failed to ingest '%s': %s", path, e)
                results.append({"file": path, "error": str(e)})
        return results
    
    # ------------------------------------------------------------------ #
    #  Close resources                                                   #
    # ------------------------------------------------------------------ #
    def close(self):
        """Close connections"""
        if hasattr(self.store, 'close'):
            self.store.close()


# ------------------------------------------------------------------ #
#  Quick Test / CLI                                                  #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    import sys

    PDF_PATHS = sys.argv[1:] or ["sample.pdf"]
    COLLECTION = "rag_index"  # Use underscore, not hyphen

    ingestor = Ingestor()

    try:
        results = ingestor.ingest_many(PDF_PATHS, collection=COLLECTION)
        for res in results:
            print(res)
    finally:
        ingestor.close()