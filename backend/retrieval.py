# retrieval.py — HyDE rewrite + ChromaDB vector search + cross-encoder re-rank.
# Heavy dependencies (chromadb, sentence-transformers) are imported lazily so
# this module can be imported on machines that only run the non-RAG parts of
# the backend (tests, CI, local dev without the full stack).
from typing import Any, Dict, List, Optional

from gemini_client import call_gemini_flash

try:
    from prompts import HYDE_REWRITE_PROMPT
except ImportError:
    HYDE_REWRITE_PROMPT = (
        "You are a clinical psychologist. Rewrite the user's message into "
        "clinical terminology suitable for a counseling corpus search."
    )

# Config
COLLECTION_NAME = "clinical_counseling"
CHROMA_DIR = "./db/chroma"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Lazy module-level caches
_collection = None
_reranker = None


def get_collection():
    # Lazy-init the ChromaDB client and the clinical-counseling collection.
    global _collection
    if _collection is not None:
        return _collection
    import chromadb
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    _collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )
    return _collection


def get_reranker():
    # Lazy-load the cross-encoder re-ranker (~90MB, slow on first use).
    global _reranker
    if _reranker is not None:
        return _reranker
    from sentence_transformers import CrossEncoder
    _reranker = CrossEncoder(CROSS_ENCODER_MODEL)
    return _reranker


async def rewrite_hyde(user_message: str, detected_signals: Optional[List[str]] = None) -> str:
    # Turn user slang into a clinical search query via the local Gemma model.
    prompt = (
        f"User message: {user_message}\n"
        f"Detected signals: {detected_signals or []}\n\n"
        "Output ONLY the clinical translation (1-2 sentences). No chatter."
    )
    return await call_gemini_flash(prompt, system=HYDE_REWRITE_PROMPT)


async def retrieve_stage1(query: str, n_results: int = 10) -> List[Dict[str, Any]]:
    # Bi-encoder broad retrieval against ChromaDB.
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=n_results)

    docs: List[Dict[str, Any]] = []
    ids = results.get("ids") or []
    if ids and ids[0]:
        for i in range(len(ids[0])):
            docs.append({
                "document": results["documents"][0][i],
                "distance": results["distances"][0][i] if results.get("distances") else 0,
            })
    return docs


async def retrieve_stage2_rerank(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: int = 3,
) -> List[str]:
    # Cross-encoder precision re-ranking. Falls back to stage-1 order on error.
    if not candidates:
        return []
    try:
        reranker = get_reranker()
        pairs = [(query, c["document"]) for c in candidates]
        scores = reranker.predict(pairs)
        for i, score in enumerate(scores):
            candidates[i]["score"] = float(score)
        ranked = sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)
        return [c["document"] for c in ranked[:top_k]]
    except Exception as err:
        print(f"Reranker failed: {err}. Falling back to Stage 1 order.")
        return [c["document"] for c in candidates[:top_k]]


async def retrieve_context(
    user_message: str,
    detected_signals: Optional[List[str]] = None,
) -> List[str]:
    # Main entry point: HyDE -> bi-encoder -> cross-encoder rerank -> top 3.
    try:
        hyde_query = await rewrite_hyde(user_message, detected_signals)
        candidates = await retrieve_stage1(hyde_query, n_results=10)
        if not candidates:
            return []
        return await retrieve_stage2_rerank(hyde_query, candidates, top_k=3)
    except Exception as err:
        print(f"Critical Retrieval Error: {err}")
        return []
