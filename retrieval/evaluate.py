import json
from retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankedRetriever

K = 5

with open("../data/eval_set.json", encoding="utf-8") as f:
    eval_set = json.load(f)

bm25 = BM25Retriever()
minilm = DenseRetriever("all-MiniLM-L6-v2", "minilm")
medcpt = DenseRetriever("ncbi/MedCPT-Article-Encoder", "medcpt",
                        query_model_name="ncbi/MedCPT-Query-Encoder")
hybrid = HybridRetriever(bm25, medcpt)
reranked = RerankedRetriever(hybrid, pool=20)

retrievers = [bm25, minilm, medcpt, hybrid, reranked]

results = {}

for r in retrievers:
    hits = 0
    hits1 = 0
    rr_total = 0.0
    per_type = {}

    for q in eval_set:
        docs = r.retrieve(q["question"], K)
        found = [d["pmid"] for d in docs]
        gold = set(q["gold_pmids"])

        hit = any(p in gold for p in found)
        hits += hit
        hits1 += bool(found) and found[0] in gold

        # reciprocal rank: 1/position of first correct result
        rr = 0.0
        for i, p in enumerate(found, 1):
            if p in gold:
                rr = 1 / i
                break
        rr_total += rr

        t = q["type"]
        per_type.setdefault(t, [0, 0])
        per_type[t][0] += hit
        per_type[t][1] += 1

    n = len(eval_set)
    results[r.name] = {
        "recall1": hits1 / n,
        "recall": hits / n,
        "mrr": rr_total / n,
        "per_type": per_type,
    }

print(f"\n{'strategy':<16}{'R@1':>8}{'R@5':>8}{'MRR':>8}")
print("-" * 40)
for name, m in results.items():
    print(f"{name:<16}{m['recall1']:>8.2f}{m['recall']:>8.2f}{m['mrr']:>8.2f}")

print("\nRecall@5 by question type")
types = sorted({q["type"] for q in eval_set})
print(f"{'strategy':<16}" + "".join(f"{t[:6]:>9}" for t in types))
print("-" * (16 + 9 * len(types)))
for name, m in results.items():
    row = f"{name:<16}"
    for t in types:
        hit, tot = m["per_type"].get(t, [0, 0])
        row += f"{(hit/tot if tot else 0):>9.2f}"
    print(row)