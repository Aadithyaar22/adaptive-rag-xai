from sentence_transformers import SentenceTransformer

from retrieval.local_store import EMBED_MODEL, LocalVectorStore


class DenseRetriever:
    def __init__(self):
        self.store = LocalVectorStore()
        self.embedder = SentenceTransformer(EMBED_MODEL)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        embedding = self.embedder.encode(query, normalize_embeddings=True)
        return [
            {
                "chunk_id": chunk_id,
                "text": doc,
                "title": meta["title"],
                "published": meta["published"],
                "chunk_index": meta["chunk_index"],
                "total_chunks": meta["total_chunks"],
                "score": round(score, 4),
                "retriever": "dense",
            }
            for chunk_id, doc, meta, score in self.store.search(embedding, top_k)
        ]
