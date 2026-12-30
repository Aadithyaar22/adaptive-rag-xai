#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
space_root="${1:?Usage: sync-space.sh SPACE_CHECKOUT}"

# The Space maintains its own Streamlit entry point, SDK config, and Linux requirements.
for file in README.md app.py requirements.txt; do
  if [[ ! -f "$space_root/$file" ]]; then
    echo "Missing Space file: $file" >&2
    exit 1
  fi
done

mkdir -p "$space_root"/{retrieval,generation,xai,data/processed}
cp "$repo_root"/retrieval/{__init__,bm25_retriever,dense_retriever,router}.py "$space_root/retrieval/"
cp "$repo_root"/generation/{__init__,generator}.py "$space_root/generation/"
cp "$repo_root"/xai/{__init__,chunk_explainer}.py "$space_root/xai/"

# Streamlit builds its index from the root copy, while BM25 uses the project layout.
corpus="$repo_root/data/processed/documents.json"
cp "$corpus" "$space_root/documents.json"
cp "$corpus" "$space_root/data/processed/documents.json"
