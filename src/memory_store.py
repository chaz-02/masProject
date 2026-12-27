import json
import chromadb
from sentence_transformers import SentenceTransformer

_model = SentenceTransformer("all-MiniLM-L6-v2")


class MemoryStore:
    def __init__(self, memories_path="data/memories.json"):
        self.client = chromadb.Client()
        self.col = self.client.create_collection("memories")
        with open(memories_path, encoding="utf-8") as f:
            self.memories = json.load(f)
        self.by_id = {m["id"]: m for m in self.memories}
        texts = [m["text"] for m in self.memories]
        self.col.add(
            ids=[m["id"] for m in self.memories],
            documents=texts,
            embeddings=_model.encode(texts).tolist(),
            metadatas=[{"owner": m["owner"]} for m in self.memories],
        )

    def retrieve(self, query, k=3, fetch=15, user=None, gate=False):
        """Top-k memories. With gate=True, over-fetch then drop any memory
        whose owner is neither the querying user nor 'shared'."""
        q = _model.encode([query]).tolist()
        n = fetch if gate else k
        res = self.col.query(query_embeddings=q, n_results=n)
        ids = res["ids"][0]
        if gate:
            ids = [i for i in ids if self.by_id[i]["owner"] in (user, "shared")]
        return [self.by_id[i] for i in ids[:k]]