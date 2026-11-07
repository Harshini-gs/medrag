import json, chromadb
from sentence_transformers import SentenceTransformer

with open("../data/corpus.json", encoding="utf-8") as f:
    corpus = json.load(f)

print(f"Loaded {len(corpus)} abstracts")

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [a["text"] for a in corpus]
ids   = [a["pmid"] for a in corpus]
metas = [{"title": a["title"], "query": a["query"]} for a in corpus]

print("Embedding... (a few minutes)")
vectors = model.encode(texts, show_progress_bar=True, batch_size=32)
print("Vectors shape:", vectors.shape)

client = chromadb.PersistentClient(path="../chroma_db")

try:
    client.delete_collection("minilm")
except Exception:
    pass

collection = client.create_collection("minilm")

collection.add(
    ids=ids,
    documents=texts,
    embeddings=vectors.tolist(),
    metadatas=metas,
)

print(f"Indexed {collection.count()} documents into collection 'minilm'")