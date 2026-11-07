import json, chromadb
from sentence_transformers import SentenceTransformer

with open("../data/corpus.json", encoding="utf-8") as f:
    corpus = json.load(f)

print(f"Loaded {len(corpus)} abstracts")

# MedCPT uses SEPARATE models for documents and queries
model = SentenceTransformer("ncbi/MedCPT-Article-Encoder")

texts = [a["text"] for a in corpus]
ids   = [a["pmid"] for a in corpus]
metas = [{"title": a["title"], "query": a["query"]} for a in corpus]

print("Embedding with MedCPT... (slower than MiniLM)")
vectors = model.encode(texts, show_progress_bar=True, batch_size=16,
                       normalize_embeddings=True)
print("Vectors shape:", vectors.shape)

client = chromadb.PersistentClient(path="../chroma_db")

try:
    client.delete_collection("medcpt")
except Exception:
    pass

collection = client.create_collection("medcpt")
collection.add(ids=ids, documents=texts, embeddings=vectors.tolist(), metadatas=metas)

print(f"Indexed {collection.count()} documents into collection 'medcpt'")