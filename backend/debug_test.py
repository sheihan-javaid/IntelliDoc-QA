# debug_index.py
import os
from dotenv import load_dotenv
from endee import Endee
from sentence_transformers import SentenceTransformer
import numpy as np

load_dotenv()

client = Endee(token=os.getenv('ENDEE_API_KEY'))
INDEX_NAME = "rag_index"

try:
    index = client.get_index(INDEX_NAME)
    print(f"✅ Found index: {INDEX_NAME}")
    
    # Generate a random query to see all results
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    test_query = "test"
    query_vec = embedder.encode([test_query], show_progress_bar=False)[0].tolist()
    
    # Query with high top_k to see all documents
    results = index.query(vector=query_vec, top_k=10)
    print(f"\nFound {len(results)} documents in index")
    
    if len(results) == 0:
        print("❌ Index is empty! No documents found.")
    else:
        print("\n" + "="*60)
        print("DOCUMENTS IN INDEX:")
        print("="*60)
        
        for i, r in enumerate(results):
            print(f"\nDocument {i+1}:")
            print(f"  ID: {r.get('id')}")
            print(f"  Similarity: {r.get('similarity', 'N/A')}")
            
            if 'meta' in r:
                print(f"  Meta keys: {list(r['meta'].keys())}")
                if 'text' in r['meta']:
                    text = r['meta']['text']
                    print(f"  Text ({len(text)} chars): {text[:200]}...")
                else:
                    print(f"  ❌ No 'text' field in meta")
                    print(f"  Meta content: {r['meta']}")
            else:
                print(f"  ❌ No meta field")
                print(f"  Result keys: {list(r.keys())}")
    
except Exception as e:
    print(f"❌ Error: {e}")