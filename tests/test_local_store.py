import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from retrieval.local_store import INDEX_PATH, LocalVectorStore, write_index


class LocalVectorStoreTests(unittest.TestCase):
    def test_cosine_search_preserves_ids_metadata_and_scores(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.sqlite3"
            rows = [("second", "other", {"paper_id": "2"}, [0, 2]),
                    ("original-id", "text", {"paper_id": "1"}, [3, 0])]
            self.assertEqual(write_index(path, rows), 2)
            store = LocalVectorStore(path)
            self.assertEqual(store.search([2, 0], 10), [
                ("original-id", "text", {"paper_id": "1"}, 1.0),
                ("second", "other", {"paper_id": "2"}, 0.0),
            ])
            self.assertEqual(store.search([2, 0], 0), [])

    def test_failed_rebuild_preserves_the_previous_index(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.sqlite3"
            row = ("one", "text", {}, [1, 0])
            write_index(path, [row])
            with self.assertRaises(ValueError):
                write_index(path, [row, ("bad", "bad", {}, [1])])
            self.assertEqual(LocalVectorStore(path).search([1, 0], 1), [("one", "text", {}, 1.0)])

    def test_shipped_index_covers_the_corpus(self):
        store = LocalVectorStore(INDEX_PATH)
        docs = json.loads(Path("data/processed/documents.json").read_text())
        self.assertEqual({chunk_id: text for chunk_id, text, _ in store.records},
                         {doc["chunk_id"]: doc["text"] for doc in docs})
        self.assertEqual(store.vectors.shape, (len(docs), 384))
