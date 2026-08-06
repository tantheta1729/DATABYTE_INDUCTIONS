import os
import sys
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import chromadb

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import EMBEDDING_MODEL, CHROMA_PERSIST_DIR, CHROMA_COLLECTION, TOP_K

_embed_model: SentenceTransformer = None
_collection = None

#                 EXPLANATION: Why embeddings are effective for semantic search
#       Embeddings convert raw text into dense, high-dimensional vectors, mapping semantically
#   similar concepts close together in vector space. This allows the system to retrieve relevant
#   context based on intent and actual meaning (e.g., matching "hypertension" with "high blood pressure"),
#   rather than relying on brittle, exact-keyword matches.
def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embed_model

def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        _collection = client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )
    return _collection

def retrieve(query: str, username: str, top_k: int = TOP_K) -> List[Dict]:
    model = _get_embed_model()
    query_embedding = model.encode([query]).tolist()
    collection = _get_collection()

    if collection.count() == 0:
        return []

    # SECURITY SCOPE: Only fetching chunks specifically uploaded by this user
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        where={"user": username},
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []
    if not results["documents"] or not results["documents"][0]:
        return []

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        if dist > 0.80:
            continue
        retrieved.append({
            "text":        doc,
            "source":      meta.get("source", "unknown"),
            "chunk_index": meta.get("chunk_index", 0),
            "distance":    round(dist, 4)
        })

    return retrieved