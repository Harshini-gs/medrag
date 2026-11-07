import json
from rank_bm25 import BM25Okapi

with open("corpus.json", encoding="utf-8") as f:
    corpus = json.load(f)

print(f"Loaded {len(corpus)} abstracts")

# BM25 works on lists of words, not sentences
tokenized = [a["text"].lower().split() for a in corpus]

bm25 = BM25Okapi(tokenized)

query = "What is the first line treatment for type 2 diabetes?"

scores = bm25.get_scores(query.lower().split())

# get indices of the top 3 scores, highest first
top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]

print(f"\nQuery: {query}\n")

for rank, i in enumerate(top, 1):
    print(f"--- Result {rank} ---")
    print("PMID: ", corpus[i]["pmid"])
    print("Title:", corpus[i]["title"])
    print("Score:", round(scores[i], 4))
    print("Text: ", corpus[i]["text"][:200], "...\n")