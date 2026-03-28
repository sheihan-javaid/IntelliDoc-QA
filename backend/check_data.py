# inspect_results.py
import os
import numpy as np
from dotenv import load_dotenv
from endee import Endee

load_dotenv()

INDEX_NAME = "rag_index"
client = Endee(token=os.getenv("ENDEE_API_KEY"))
index = client.get_index(INDEX_NAME)

print(f"Index: {INDEX_NAME}")
print()

# Query with a random vector to see full result structure
test_vector = np.random.rand(384).tolist()
results = index.query(vector=test_vector, top_k=2)

print(f"Query returned {len(results)} results")
print("\n" + "="*60)
print("FULL RESULT STRUCTURE:")
print("="*60)

for i, result in enumerate(results):
    print(f"\nResult {i+1}:")
    print(f"Type: {type(result)}")
    print(f"Keys: {result.keys() if isinstance(result, dict) else 'Not a dict'}")
    print(f"Full result: {result}")
    print("-"*40)

# Also try to get a specific document by ID
print("\n" + "="*60)
print("TRYING TO GET DOCUMENT BY ID:")
print("="*60)
try:
    # If there's a get method
    if hasattr(index, 'get'):
        doc = index.get("doc_0")
        print(f"Document doc_0: {doc}")
    else:
        print("No get method available")
except Exception as e:
    print(f"Could not get doc: {e}")