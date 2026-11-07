from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
vecs = model.encode(["heart attack", "myocardial infarction", "broken leg"])

print(vecs.shape)