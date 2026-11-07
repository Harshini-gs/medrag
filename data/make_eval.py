import json, os, random

CORPUS = "corpus.json"
EVAL   = "eval_set.json"

TYPES = {
    "1": "natural",
    "2": "abbreviation",
    "3": "drug",
    "4": "specific",
}

with open(CORPUS, encoding="utf-8") as f:
    corpus = json.load(f)

eval_set = []
if os.path.exists(EVAL):
    with open(EVAL, encoding="utf-8") as f:
        eval_set = json.load(f)

used = {q["gold_pmids"][0] for q in eval_set if q["gold_pmids"]}
print(f"Loaded {len(eval_set)} existing questions\n")

pool = [a for a in corpus if a["pmid"] not in used]
random.shuffle(pool)


def save():
    with open(EVAL, "w", encoding="utf-8") as f:
        json.dump(eval_set, f, indent=2)


for art in pool:
    counts = {}
    for q in eval_set:
        counts[q["type"]] = counts.get(q["type"], 0) + 1

    print("=" * 75)
    print(f"TOTAL SO FAR: {len(eval_set)}   {counts}")
    print("=" * 75)
    print(f"PMID : {art['pmid']}")
    print(f"TITLE: {art['title']}")
    print(f"\n{art['text'][:900]}")
    print("-" * 75)
    print("Type a QUESTION this abstract answers")
    print("  [enter] = skip    [q] = quit and save")

    question = input("\n> ").strip()

    if question.lower() == "q":
        break
    if not question:
        continue

    print("\nType:  1=natural  2=abbreviation  3=drug  4=specific")
    t = input("> ").strip()
    qtype = TYPES.get(t, "natural")

    eval_set.append({
        "qid": f"q{len(eval_set)+1:03d}",
        "question": question,
        "gold_pmids": [art["pmid"]],
        "type": qtype,
        "answerable": True,
    })
    save()
    print(f"\n  Saved. {len(eval_set)} total.\n")

save()
print(f"\nDone. {len(eval_set)} questions in {EVAL}")