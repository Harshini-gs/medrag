import json

with open("corpus.json", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total abstracts: {len(data)}")

# how many per topic
counts = {}
for a in data:
    counts[a["query"]] = counts.get(a["query"], 0) + 1
for q, n in counts.items():
    print(f"  {n:4d}  {q}")

# how long are they
lengths = [len(a["text"].split()) for a in data]
print(f"\nWords per abstract: min {min(lengths)}, max {max(lengths)}, avg {sum(lengths)//len(lengths)}")

# look at one
print("\n--- Example ---")
print("PMID: ", data[0]["pmid"])
print("Title:", data[0]["title"])
print("Text: ", data[0]["text"][:400], "...")