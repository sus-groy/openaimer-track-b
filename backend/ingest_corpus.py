import chromadb
from chromadb.utils import embedding_functions
from datasets import load_dataset
import os

# ── Config ──
COLLECTION_NAME = "clinical_counseling"
CHROMA_DIR = "./db/chroma"
EMBEDDING_MODEL = "all-MiniLM-L6-v2" 

def ingest():
    """One-time ingestion: Load HF dataset -> Chunk -> Embed -> ChromaDB."""
    
    # 1. Initialize Chroma Client
    if not os.path.exists(CHROMA_DIR):
        os.makedirs(CHROMA_DIR)
        
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    
    # 2. Define Embedding Function (MiniLM is fast for local CPU)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    
    # 3. Create or Get Collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn
    )

    # 4. Check if already ingested
    if collection.count() > 0:
        print(f"Collection '{COLLECTION_NAME}' already contains {collection.count()} docs. Skipping.")
        return

    print("Fetching dataset from HuggingFace...")
    ds = load_dataset("Amod/mental_health_counseling_conversations", split="train")

    documents = []
    metadatas = []
    ids = []

    print("Processing 3.5k rows...")
    for i, row in enumerate(ds):
        # We store both user context and therapist response so the vector search
        # can match against the 'situation' or the 'solution'.
        combined_text = f"[USER]: {row['Context']}\n[RESPONSE]: {row['Response']}"
        
        documents.append(combined_text)
        metadatas.append({"source": "amod_counseling", "row_index": i})
        ids.append(f"doc_{i}")

    # 5. Add to Chroma in batches (to prevent memory/API overflow)
    batch_size = 500
    for i in range(0, len(documents), batch_size):
        collection.add(
            documents=documents[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
            ids=ids[i:i + batch_size]
        )
        print(f"Ingested {i + len(documents[i:i + batch_size])}/{len(documents)}...")

    print(f"✅ Success! Ingested {collection.count()} documents into {CHROMA_DIR}")

if __name__ == "__main__":
    ingest()