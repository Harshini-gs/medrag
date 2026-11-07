import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("minilm")

query =  "MI management"

qvec = model.encode([query])

results = collection.query(
    query_embeddings=qvec.tolist(),
    n_results=3,
)

print(f"Query: {query}\n")

for i in range(len(results["ids"][0])):
    print(f"--- Result {i+1} ---")
    print("PMID: ", results["ids"][0][i])
    print("Title:", results["metadatas"][0][i]["title"])
    print("Score:", round(results["distances"][0][i], 4))
    print("Text: ", results["documents"][0][i][:250], "...\n")