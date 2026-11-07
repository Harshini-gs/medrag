from retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankedRetriever

bm25 = BM25Retriever()
minilm = DenseRetriever("all-MiniLM-L6-v2", "minilm")
medcpt = DenseRetriever("ncbi/MedCPT-Article-Encoder", "medcpt",
                        query_model_name="ncbi/MedCPT-Query-Encoder")

hybrid = HybridRetriever(bm25, medcpt)
reranked = RerankedRetriever(hybrid)

retrievers = [bm25, minilm, medcpt, hybrid, reranked]

QUERIES = [
    "MI management",
    "What is the first line treatment for type 2 diabetes?",
]

for query in QUERIES:
    print("=" * 70)
    print(f"QUERY: {query}")
    for r in retrievers:
        print(f"\n[{r.name}]")
        for doc in r.retrieve(query, 3):
            print(f"  {doc['rank']}. ({doc['score']:.4f}) {doc['title'][:60]}")
    print()