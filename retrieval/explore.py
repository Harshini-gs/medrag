from retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankedRetriever

bm25 = BM25Retriever()
minilm = DenseRetriever("all-MiniLM-L6-v2", "minilm")
medcpt = DenseRetriever("ncbi/MedCPT-Article-Encoder", "medcpt",
                        query_model_name="ncbi/MedCPT-Query-Encoder")
hybrid = HybridRetriever(bm25, medcpt)
reranked = RerankedRetriever(hybrid)

retrievers = [bm25, minilm, medcpt, hybrid, reranked]

QUERIES = [
    ("natural",      "What is the first-line treatment for type 2 diabetes?"),
    ("natural",      "How should acute asthma exacerbations be managed?"),
    ("natural",      "What lifestyle changes help lower blood pressure?"),
    ("abbreviation", "MI management"),
    ("abbreviation", "CKD progression risk factors"),
    ("abbreviation", "HTN first line therapy"),
    ("abbreviation", "T2DM glycemic control"),
    ("drug",         "dapagliflozin cardiovascular outcomes"),
    ("drug",         "GLP-1 receptor agonist weight loss"),
    ("specific",     "What is the recommended HbA1c target in elderly patients?"),
]

for qtype, query in QUERIES:
    print("=" * 78)
    print(f"[{qtype}]  {query}")
    print("=" * 78)
    for r in retrievers:
        top = r.retrieve(query, 3)
        print(f"\n  {r.name}")
        for d in top:
            print(f"    {d['rank']}. {d['title'][:62]}")
    print()