"""Export a trusted legacy Chroma collection using an isolated legacy environment."""
import argparse
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from retrieval.local_store import INDEX_PATH, write_index


def migrate(source, destination, collection_name):
    # Chroma is needed only in the one-off migration environment.
    import chromadb

    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if not (source / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"No Chroma database found in {source}")
    if destination.is_relative_to(source) or destination.exists():
        raise FileExistsError(f"Choose a new destination outside the legacy directory: {destination}")

    with TemporaryDirectory() as directory:
        copied_source = Path(directory) / "chroma"
        copytree(source, copied_source)
        collection = chromadb.PersistentClient(path=str(copied_source)).get_collection(collection_name)
        expected = collection.count()

        def rows():
            count = 0
            for offset in range(0, expected, 128):
                batch = collection.get(limit=128, offset=offset, include=["documents", "metadatas", "embeddings"])
                for row in zip(batch["ids"], batch["documents"], batch["metadatas"], batch["embeddings"], strict=True):
                    count += 1
                    yield row
            if count != expected:
                raise ValueError(f"Expected {expected} legacy chunks, read {count}")

        return write_index(destination, rows())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=INDEX_PATH)
    parser.add_argument("--collection", default="arxiv_ml_papers")
    args = parser.parse_args()
    print(f"Migrated {migrate(args.source, args.destination, args.collection)} chunks to {args.destination}")
