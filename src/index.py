import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHROMA_PATH = "chroma_db"
COLLECTION = "rbi_regs"
CHUNKS_FILE = Path("data/chunks.jsonl")


def main():
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    kept = [c for c in chunks if len(c["text"]) >= 60]
    print(f"{len(chunks)} chunks, skipping {len(chunks) - len(kept)} tiny ones")

    print("Loading embedding model (first run downloads ~130 MB)...")
    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(
        [c["embed_text"] for c in kept],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(COLLECTION)  # rebuild from scratch each run
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    col.add(
        ids=[c["id"] for c in kept],
        embeddings=embeddings.tolist(),
        documents=[c["text"] for c in kept],
        metadatas=[
            {
                "source": c["source"],
                "doc_title": c["doc_title"],
                "page_start": c["page_start"],
                "page_end": c["page_end"],
            }
            for c in kept
        ],
    )
    print(f"Indexed {col.count()} chunks into '{COLLECTION}' at ./{CHROMA_PATH}")


if __name__ == "__main__":
    main()