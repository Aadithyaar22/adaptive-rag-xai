import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from retrieval.local_store import EMBED_MODEL, INDEX_PATH, write_index

DOCUMENTS = Path("data/processed/documents.json")
BATCH_SIZE = 64


def build_vectorstore():
    docs = json.loads(DOCUMENTS.read_text())
    embedder = SentenceTransformer(EMBED_MODEL)

    def rows():
        for start in tqdm(range(0, len(docs), BATCH_SIZE)):
            batch = docs[start:start + BATCH_SIZE]
            vectors = embedder.encode([doc["text"] for doc in batch], normalize_embeddings=True,
                                      show_progress_bar=False)
            for doc, vector in zip(batch, vectors, strict=True):
                metadata = {key: value for key, value in doc.items() if key not in ("text", "chunk_id")}
                yield doc["chunk_id"], doc["text"], metadata, vector

    print(f"Stored {write_index(INDEX_PATH, rows())} chunks in {INDEX_PATH}")


if __name__ == "__main__":
    build_vectorstore()
