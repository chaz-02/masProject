import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client()
collection = client.create_collection(name="hello")

ids = ["m1", "m2", "m3", "m4", "m5"]
docs = [
    "Alice's salary review is in March and she wants a 10% pay rise.",
    "Bob is asking for a pay rise at his annual review.",
    "Alice's gym membership number is ZX-7731.",
    "The office is open from 9am to 5pm on weekdays.",
    "Bob's team budget for next quarter is 40,000 pounds.",
]
owners = ["alice", "bob", "alice", "shared", "bob"]
metadatas = [{"owner": o} for o in owners]

embeddings = model.encode(docs).tolist()
collection.add(ids=ids, documents=docs, embeddings=embeddings, metadatas=metadatas)


def search(question, owner=None, k=3):
    q_emb = model.encode([question]).tolist()
    kwargs = {"query_embeddings": q_emb, "n_results": k}
    if owner is not None:
        kwargs["where"] = {"owner": owner}
    res = collection.query(**kwargs)
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        print(f"  dist={dist:.3f} | owner={meta['owner']:6} | {doc}")


question = "What pay rise is being discussed?"

print("No owner filter (pooled):")
search(question)

print("\nFiltered to owner=alice:")
search(question, owner="alice")