import json, random

with open("corpus.json", encoding="utf-8") as f:
    corpus = json.load(f)

random.seed(11)          # change the number for a different batch
sample = random.sample(corpus, 10)

for a in sample:
    print(f"PMID: {a['pmid']}")
    print(f"TITLE: {a['title']}")
    print(f"TEXT: {a['text'][:700]}")
    print()