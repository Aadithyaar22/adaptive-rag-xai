#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
space_root="${1:?Usage: sync-space.sh SPACE_CHECKOUT}"

# Keep the Space UI and SDK config while migrating its index initialization.
for file in README.md app.py requirements.txt; do
  if [[ ! -f "$space_root/$file" ]]; then
    echo "Missing Space file: $file" >&2
    exit 1
  fi
done

python3 "$repo_root/scripts/migrate_space_app.py" "$space_root"

mkdir -p "$space_root"/{retrieval,generation,xai,data/processed}
cp "$repo_root"/retrieval/{__init__,bm25_retriever,dense_retriever,local_store,router}.py "$space_root/retrieval/"
cp "$repo_root"/generation/{__init__,generator}.py "$space_root/generation/"
cp "$repo_root"/xai/{__init__,chunk_explainer}.py "$space_root/xai/"

# The old corpus location remains available for existing Space checkouts.
corpus="$repo_root/data/processed/documents.json"
cp "$corpus" "$space_root/documents.json"
cp "$corpus" "$space_root/data/processed/documents.json"
cp "$repo_root/data/vector_index.sqlite3" "$space_root/data/vector_index.sqlite3"
