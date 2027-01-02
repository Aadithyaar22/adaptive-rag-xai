"""Persistent local vectors with exact cosine search."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

INDEX_PATH = Path("data/vector_index.sqlite3")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def _vector(value):
    vector = np.asarray(value, dtype="<f4")
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("Expected a nonempty, finite vector")
    return vector


def write_index(path, rows):
    """Replace the index only after all rows have been written successfully."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
    try:
        dimension = None
        count = 0
        with closing(sqlite3.connect(staging)) as db, db:
            db.execute("CREATE TABLE chunks (id TEXT PRIMARY KEY NOT NULL, document TEXT NOT NULL, "
                       "metadata TEXT NOT NULL, vector BLOB NOT NULL)")
            for chunk_id, document, metadata, value in rows:
                vector = _vector(value)
                if dimension is None:
                    dimension = vector.size
                elif vector.size != dimension:
                    raise ValueError("Inconsistent vector dimensions")
                db.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                           (chunk_id, document, json.dumps(metadata, sort_keys=True), vector.tobytes()))
                count += 1
            if not count:
                raise ValueError("Cannot create an empty vector index")
        staging.replace(path)
        return count
    finally:
        staging.unlink(missing_ok=True)


class LocalVectorStore:
    def __init__(self, path=INDEX_PATH):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run python -m retrieval.vectorstore")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT id, document, metadata, vector FROM chunks ORDER BY id").fetchall()
        self.records = [(chunk_id, document, json.loads(meta)) for chunk_id, document, meta, _ in rows]
        vectors = np.stack([np.frombuffer(value, dtype="<f4") for _, _, _, value in rows])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)

    def search(self, value, top_k):
        query = _vector(value)
        if query.size != self.vectors.shape[1]:
            raise ValueError("Query and index vector dimensions differ")
        if top_k <= 0:
            return []
        norm = np.linalg.norm(query)
        scores = np.clip(self.vectors @ (query / norm if norm else query), -1, 1)
        indexes = np.argsort(-scores, kind="stable")[:top_k]
        return [(*self.records[i], float(scores[i])) for i in indexes]
