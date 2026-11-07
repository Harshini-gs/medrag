import json

with open("abstracts.json", encoding="utf-8") as f:
    data = json.load(f)

print(f"Before: {len(data)}")

MIN_WORDS = 50
MAX_WORDS = 600

cleaned = []
for a in data:
    n = len(a["text"].split())
    if MIN_WORDS <= n <= MAX_WORDS:
        cleaned.append(a)

print(f"After:  {len(cleaned)}")
print(f"Removed {len(data) - len(cleaned)}")

lengths = [len(a["text"].split()) for a in cleaned]
print(f"\nWords per abstract: min {min(lengths)}, max {max(lengths)}, avg {sum(lengths)//len(lengths)}")

counts = {}
for a in cleaned:
    counts[a["query"]] = counts.get(a["query"], 0) + 1
for q, n in counts.items():
    print(f"  {n:4d}  {q}")

with open("corpus.json", "w", encoding="utf-8") as f:
    json.dump(cleaned, f, indent=2)

print("\nSaved to corpus.json")