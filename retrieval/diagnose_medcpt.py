import json, numpy as np
from sentence_transformers import SentenceTransformer

with open("corpus.json", encoding="utf-8") as f:
    corpus = json.load(f)

m = SentenceTransformer("ncbi/MedCPT-Article-Encoder")
print("max_seq_length:", m.max_seq_length)

v = m.encode([a["text"] for a in corpus[:50]])
norms = np.linalg.norm(v, axis=1)
print("vector norms: min %.2f max %.2f mean %.2f" % (norms.min(), norms.max(), norms.mean()))