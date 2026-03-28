# ingest_pdf_fixed.py
import os
from dotenv import load_dotenv
from endee import Endee
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

load_dotenv()

# Initialize
client = Endee(token=os.getenv('ENDEE_API_KEY'))
INDEX_NAME = "rag_index"
index = client.get_index(INDEX_NAME)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Load PDF
pdf_path = "sample.pdf"
if not os.path.exists(pdf_path):
    print(f"❌ {pdf_path} not found!")
    exit(1)

print(f"📄 Processing {pdf_path}...")

# Extract text
reader = PdfReader(pdf_path)
text = ""
for page_num, page in enumerate(reader.pages):
    page_text = page.extract_text()
    if page_text:
        text += page_text + "\n"
        print(f"  Page {page_num + 1}: {len(page_text)} chars")
    else:
        print(f"  ⚠️ Page {page_num + 1}: No text found")

print(f"\n📝 Total extracted: {len(text)} characters")

if not text.strip():
    print("❌ No text extracted from PDF!")
    exit(1)

# Chunk text
def chunk_text(text, chunk_size=500, chunk_overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
    return chunks

chunks = chunk_text(text)
print(f"✂️ Created {len(chunks)} chunks")

if len(chunks) == 0:
    print("❌ No chunks created!")
    exit(1)

# Show first chunk preview
print(f"\n📖 First chunk preview: {chunks[0][:150]}...")

# Generate embeddings
print("\n🔢 Generating embeddings...")
vectors = embedder.encode(chunks, show_progress_bar=True)

# Prepare records
records = []
for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
    records.append({
        "id": f"sample_{i}",
        "vector": vector.tolist(),
        "meta": {
            "text": chunk,
            "source": pdf_path,
            "chunk_index": i,
            "chunk_count": len(chunks)
        }
    })

# Upsert
print(f"\n💾 Upserting {len(records)} records...")
try:
    index.upsert(records)
    print("✅ Successfully ingested PDF!")
    
    # Verify by querying
    print("\n🔍 Verifying with a test query...")
    test_query = chunks[0][:50]  # First 50 chars of first chunk
    test_vec = embedder.encode([test_query], show_progress_bar=False)[0].tolist()
    results = index.query(vector=test_vec, top_k=1)
    
    if results:
        result = results[0]
        print(f"✅ Verification query returned result")
        print(f"   ID: {result.get('id')}")
        if 'meta' in result and 'text' in result['meta']:
            print(f"   Text found: {result['meta']['text'][:100]}...")
            print("\n🎉 All tests passed! Your PDF is now searchable.")
        else:
            print(f"   ⚠️ Result structure: {result.keys()}")
    else:
        print("⚠️ Verification query returned no results")
        
except Exception as e:
    print(f"❌ Failed: {e}")