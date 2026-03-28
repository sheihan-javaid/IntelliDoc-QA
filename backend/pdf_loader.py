import os
import logging
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

def load_pdf(file_path: str) -> str:
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    logger.info("Loading PDF: '%s'", file_path)

    try:
        reader = PdfReader(file_path)
        pages = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages.append(text)
            else:
                logger.warning("Page %d returned no text (possibly scanned/image).", i + 1)

        full_text = "\n".join(pages)
        logger.info(
            "Loaded %d/%d pages, %d characters extracted.",
            len(pages), len(reader.pages), len(full_text)
        )
        return full_text

    except Exception as e:
        raise RuntimeError(f"Failed to read PDF '{file_path}': {e}") from e

def load_pdfs(file_paths: list[str]) -> dict[str, str]:
    results = {}
    for path in file_paths:
        try:
            results[os.path.basename(path)] = load_pdf(path)
        except Exception as e:
            logger.error("Skipping '%s': %s", path, e)
    return results

def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    if not text or not text.strip():
        raise ValueError("Input text is empty or whitespace only.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = splitter.split_text(text)
    logger.info(
        "Split into %d chunks (size=%d, overlap=%d).",
        len(chunks), chunk_size, chunk_overlap
    )
    return chunks

def load_and_chunk(
    file_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    text = load_pdf(file_path)
    return chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "sample.pdf"

    print(f"Loading: {path}")
    print("-" * 60)

    try:
        text = load_pdf(path)
        print(f"Characters extracted : {len(text)}")
        print(f"Preview (first 300)  :\n{text[:300]}")
        print("-" * 60)
    except Exception as e:
        print(f"Error loading PDF: {e}")
        sys.exit(1)

    chunks = chunk_text(text)
    print(f"Chunks (default 500/100) : {len(chunks)}")
    for i, chunk in enumerate(chunks[:3]):
        print(f"  [{i}] {chunk[:80]}...")
    print("-" * 60)

    chunks_small = chunk_text(text, chunk_size=200, chunk_overlap=40)
    print(f"Chunks (200/40)  : {len(chunks_small)}")

    chunks_large = chunk_text(text, chunk_size=1000, chunk_overlap=200)
    print(f"Chunks (1000/200): {len(chunks_large)}")
    print("-" * 60)

    chunks_direct = load_and_chunk(path)
    print(f"load_and_chunk() : {len(chunks_direct)} chunks")