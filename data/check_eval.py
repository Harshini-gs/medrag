import json

with open("eval_set.json", encoding="utf-8") as f:
    data = json.load(f)

print(f"Questions: {len(data)}")

counts = {}
for q in data:
    counts[q["type"]] = counts.get(q["type"], 0) + 1
print("By type:", counts)

with open("corpus.json", encoding="utf-8") as f:
    pmids = {a["pmid"] for a in json.load(f)}

bad = [q["qid"] for q in data if not set(q["gold_pmids"]).issubset(pmids)]
print("Bad gold PMIDs:", bad if bad else "none")

ids = [q["qid"] for q in data]
dupes = {i for i in ids if ids.count(i) > 1}
print("Duplicate qids:", dupes if dupes else "none")