"""
index_docs.py — Build a local FAISS vector index from Markdown files in DOCS_DIR.

Usage:
    python index_docs.py

This script:
1. Reads every .md file inside data/startup_docs/ (recursive).
2. Splits them into overlapping chunks.
3. Embeds each chunk using a lightweight local sentence-transformer model
   (all-MiniLM-L6-v2 — ~90 MB, runs on CPU).
4. Saves the FAISS index + metadata to vector_store/.

Re-run any time you add or update reference documents.
"""
import os
import json
import pickle
import argparse
from pathlib import Path

# ---------------------------------------------------------------------------
# Lazy imports with friendly error messages
# ---------------------------------------------------------------------------
try:
    import numpy as np
except ImportError:
    raise SystemExit("numpy not found. Run: pip install numpy")

try:
    import faiss
except ImportError:
    raise SystemExit("faiss-cpu not found. Run: pip install faiss-cpu")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise SystemExit(
        "sentence-transformers not found. Run: pip install sentence-transformers"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_markdown_files(docs_dir: str) -> list[dict]:
    """Return list of {source, text} dicts from all .md files."""
    docs = []
    for path in sorted(Path(docs_dir).rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": str(path), "text": text})
    return docs


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping character-level chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += chunk_size - overlap
    return chunks


def build_index(docs_dir: str, vector_store_dir: str, chunk_size: int, overlap: int):
    """Main indexing routine."""
    print(f"📂 Reading documents from: {docs_dir}")
    docs = read_markdown_files(docs_dir)
    if not docs:
        raise SystemExit(
            f"No .md files found in '{docs_dir}'. "
            "Make sure data/startup_docs/ contains Markdown reference files."
        )
    print(f"   Found {len(docs)} document(s).")

    # Build chunks
    all_chunks: list[dict] = []
    for doc in docs:
        for i, chunk in enumerate(chunk_text(doc["text"], chunk_size, overlap)):
            all_chunks.append(
                {
                    "id": len(all_chunks),
                    "source": doc["source"],
                    "chunk_index": i,
                    "text": chunk,
                }
            )
    print(f"   Created {len(all_chunks)} text chunk(s).")

    # Embed
    print("🔄 Loading embedding model (all-MiniLM-L6-v2) …")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in all_chunks]
    print(f"🔄 Embedding {len(texts)} chunk(s) …")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)

    # Normalise for cosine similarity via inner product
    faiss.normalize_L2(embeddings)

    # Build FAISS flat inner-product index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"✅ FAISS index built — {index.ntotal} vectors, dim={dim}.")

    # Persist
    os.makedirs(vector_store_dir, exist_ok=True)
    index_path = os.path.join(vector_store_dir, "index.faiss")
    meta_path = os.path.join(vector_store_dir, "metadata.pkl")
    model_name_path = os.path.join(vector_store_dir, "model_name.txt")

    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump(all_chunks, f)
    with open(model_name_path, "w") as f:
        f.write("all-MiniLM-L6-v2")

    print(f"💾 Saved index  → {index_path}")
    print(f"💾 Saved metadata → {meta_path}")
    print("🎉 Indexing complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS vector index from docs")
    parser.add_argument(
        "--docs-dir",
        default=os.environ.get("DOCS_DIR", "data/startup_docs"),
        help="Directory containing .md reference files",
    )
    parser.add_argument(
        "--vector-store-dir",
        default=os.environ.get("VECTOR_STORE_DIR", "vector_store"),
        help="Directory to save the FAISS index and metadata",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=int(os.environ.get("CHUNK_SIZE", "800")),
        help="Character chunk size (default 800)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=int(os.environ.get("CHUNK_OVERLAP", "100")),
        help="Chunk overlap in characters (default 100)",
    )
    args = parser.parse_args()
    build_index(args.docs_dir, args.vector_store_dir, args.chunk_size, args.overlap)
