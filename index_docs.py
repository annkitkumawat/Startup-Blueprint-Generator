"""
index_docs.py - Build a local vector index from Markdown files in DOCS_DIR.

Uses a pure-numpy dot-product store (no FAISS DLL required).
Embeddings are produced by sentence-transformers (all-MiniLM-L6-v2, CPU-only).

Usage:
    python index_docs.py

Re-run any time you add or update reference documents.
"""
import os
import pickle
import argparse
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise SystemExit("numpy not found. Run: pip install numpy")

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
    docs = []
    for path in sorted(Path(docs_dir).rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": str(path), "text": text})
    return docs


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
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
    print("Reading documents from: " + docs_dir)
    docs = read_markdown_files(docs_dir)
    if not docs:
        raise SystemExit(
            "No .md files found in '" + docs_dir + "'. "
            "Make sure data/startup_docs/ contains Markdown reference files."
        )
    print("   Found " + str(len(docs)) + " document(s).")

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
    print("   Created " + str(len(all_chunks)) + " text chunk(s).")

    # Embed
    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in all_chunks]
    print("Embedding " + str(len(texts)) + " chunk(s)...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)

    # L2-normalise for cosine similarity via dot product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    embeddings = embeddings / norms

    os.makedirs(vector_store_dir, exist_ok=True)
    store_path = os.path.join(vector_store_dir, "vector_store.pkl")

    store = {
        "embeddings": embeddings,
        "metadata": all_chunks,
        "model_name": "all-MiniLM-L6-v2",
        "dim": embeddings.shape[1],
    }
    with open(store_path, "wb") as f:
        pickle.dump(store, f)

    print("Vector store built: " + str(len(all_chunks)) + " vectors, dim=" + str(embeddings.shape[1]))
    print("Saved -> " + store_path)
    print("Indexing complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build vector index from docs")
    parser.add_argument("--docs-dir",         default=os.environ.get("DOCS_DIR", "data/startup_docs"))
    parser.add_argument("--vector-store-dir", default=os.environ.get("VECTOR_STORE_DIR", "vector_store"))
    parser.add_argument("--chunk-size",  type=int, default=int(os.environ.get("CHUNK_SIZE", "800")))
    parser.add_argument("--overlap",     type=int, default=int(os.environ.get("CHUNK_OVERLAP", "100")))
    args = parser.parse_args()
    build_index(args.docs_dir, args.vector_store_dir, args.chunk_size, args.overlap)
