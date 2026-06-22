import faiss
import numpy as np
import os
import pickle

FAISS_INDEX_PATH = "data/faiss_index.bin"
FAISS_METADATA_PATH = "data/faiss_metadata.pkl"

class FAISSStore:
    def __init__(self, embedding_dim: int = 768):
        self.embedding_dim = embedding_dim
        self.index = None  # initialized lazily on first add
        self.id_map = []
        self.load()

    def _ensure_index(self, dim: int):
        """Initialize index with correct dimensions on first use."""
        if self.index is None:
            self.embedding_dim = dim
            self.index = faiss.IndexFlatL2(dim)

    def add_embedding(self, note_id: str, embedding: list) -> int:
        vec = np.array([embedding], dtype=np.float32)
        self._ensure_index(vec.shape[1])  # set dim from actual embedding
        self.index.add(vec)
        self.id_map.append(note_id)
        self.save()
        return len(self.id_map) - 1

    def search(self, query_embedding: list, top_k: int = 5) -> list:
        if self.index is None or self.index.ntotal == 0:
            return []
        vec = np.array([query_embedding], dtype=np.float32)
        top_k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(vec, top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            results.append({
                "faiss_index": int(idx),
                "note_id": self.id_map[idx] if idx < len(self.id_map) else None,
                "distance": float(dist),
                "similarity_score": float(1 / (1 + dist))
            })
        return sorted(results, key=lambda x: x["similarity_score"], reverse=True)

    def rebuild_index(self, notes: list[dict], get_embedding_fn) -> None:
        """Reset: self.index = None so it gets lazy initialized with the new first note's dimensions"""
        self.index = None
        self.id_map = []
        for note in notes:
            embedding = get_embedding_fn(note["text"])
            vec = np.array([embedding], dtype=np.float32)
            self._ensure_index(vec.shape[1])
            self.index.add(vec)
            self.id_map.append(note["id"])
        self.save()

    def save(self):
        if self.index is not None:
            os.makedirs("data", exist_ok=True)
            faiss.write_index(self.index, FAISS_INDEX_PATH)
            with open(FAISS_METADATA_PATH, "wb") as f:
                pickle.dump({"id_map": self.id_map, "dim": self.embedding_dim}, f)

    def load(self):
        try:
            if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_METADATA_PATH):
                self.index = faiss.read_index(FAISS_INDEX_PATH)
                with open(FAISS_METADATA_PATH, "rb") as f:
                    meta = pickle.load(f)
                    self.id_map = meta.get("id_map", [])
                    self.embedding_dim = meta.get("dim", 768)
        except Exception:
            self.index = None
            self.id_map = []

    def get_total_vectors(self) -> int:
        if self.index is None:
            return 0
        return self.index.ntotal
