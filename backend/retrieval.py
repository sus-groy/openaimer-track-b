import os
import google.generativeai as genai
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import CrossEncoder

# Try to import from Person 1, fallback to placeholder if they haven't shipped
try:
    from prompts import HYDE_REWRITE_PROMPT
except ImportError:
    HYDE_REWRITE_PROMPT = "You are a clinical psychologist. Rewrite the user's message into clinical terminology."

# ── Config ──
COLLECTION_NAME = "clinical_counseling"
CHROMA_DIR = "./db/chroma"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model_flash = genai.GenerativeModel("gemini-2.0-flash") # Use latest Flash for HyDE

# Persistent state
_collection = None
_reranker = None

def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
        _collection = client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)
    return _collection

def get_reranker():
    global _reranker
    if _reranker is None:
        # Lazy load to save memory if not needed
        _reranker = CrossEncoder(CROSS_ENCODER_MODEL)
    return _reranker

async def rewrite_hyde(user_message: str, detected_signals: list[str] = None) -> str:
    """HyDE: Translates user slang into clinical concepts."""
    prompt = f"""
    {HYDE_REWRITE_PROMPT}
    
    User message: {user_message}
    Detected signals: {detected_signals or []}

    Output ONLY the clinical translation (1-2 sentences). No chatter.
    """
    response = await model_flash.generate_content_async(prompt)
    return response.text.strip()

async def retrieve_stage1(query: str, n_results: int = 10) -> list[dict]:
    """Broad Retrieval via Bi-Encoder."""
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=n_results)
    
    docs = []
    if results["ids"]:
        for i in range(len(results["ids"][0])):
            docs.append({
                "document": results["documents"][0][i],
                "distance": results["distances"][0][i]
            })
    return docs

async def retrieve_stage2_rerank(query: str, candidates: list[dict], top_k: int = 3) -> list[str]:
    """Precision Re-Ranking via Cross-Encoder."""
    if not candidates: return []
    
    try:
        reranker = get_reranker()
        pairs = [(query, c["document"]) for c in candidates]
        scores = reranker.predict(pairs)
        
        # Combine and sort by score descending
        for i, score in enumerate(scores):
            candidates[i]["score"] = score
            
        ranked = sorted(candidates, key=lambda x: x["score"], reverse=True)
        return [c["document"] for c in ranked[:top_k]]
    except Exception as e:
        print(f"Reranker failed: {e}. Falling back to Stage 1 order.")
        return [c["document"] for c in candidates[:top_k]]

async def retrieve_context(user_message: str, detected_signals: list[str] = None) -> list[str]:
    """Main Entry Point for the Pipeline."""
    try:
        # 1. HyDE Rewrite
        hyde_query = await rewrite_hyde(user_message, detected_signals)
        
        # 2. Stage 1 Retrieval
        candidates = await retrieve_stage1(hyde_query, n_results=10)
        





    
        # 3. Stage 2 Rerank
        final_chunks = await retrieve_stage2_rerank(hyde_query, candidates, top_k=3)
        
        return final_chunks
    except Exception as e:
        print(f"Critical Retrieval Error: {e}")
        return []