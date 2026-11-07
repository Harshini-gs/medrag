import json
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sentence_transformers import SentenceTransformer, CrossEncoder


class BaseRetriever:
    """Every strategy must implement retrieve() with this exact signature."""
    name = "base"

    def retrieve(self, query: str, k: int) -> list[dict]:
        raise NotImplementedError


class BM25Retriever(BaseRetriever):
    name = "bm25"

    def __init__(self, corpus_path="../data/corpus.json"):
        with open(corpus_path, encoding="utf-8") as f:
            self.corpus = json.load(f)
        tokenized = [a["text"].lower().split() for a in self.corpus]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query, k):
        scores = self.bm25.get_scores(query.lower().split())
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            {
                "pmid": self.corpus[i]["pmid"],
                "title": self.corpus[i]["title"],
                "text": self.corpus[i]["text"],
                "score": float(scores[i]),
                "rank": rank,
            }
            for rank, i in enumerate(top, 1)
        ]


class DenseRetriever(BaseRetriever):
    def __init__(self, model_name, collection_name, db_path="../chroma_db", query_model_name=None):
        self.name = collection_name
        self.model = SentenceTransformer(query_model_name or model_name)
        client = chromadb.PersistentClient(path=db_path)
        self.collection = client.get_collection(collection_name)

    def retrieve(self, query, k):
        qvec = self.model.encode([query], normalize_embeddings=True)
        res = self.collection.query(query_embeddings=qvec.tolist(), n_results=k)
        return [
            {
                "pmid": res["ids"][0][i],
                "title": res["metadatas"][0][i]["title"],
                "text": res["documents"][0][i],
                "score": float(res["distances"][0][i]),
                "rank": i + 1,
            }
            for i in range(len(res["ids"][0]))
        ]

class HybridRetriever(BaseRetriever):
    """Fuses two retrievers with Reciprocal Rank Fusion."""
    name = "hybrid"

    def __init__(self, retriever_a, retriever_b, pool=50, rrf_k=60):
        self.a = retriever_a
        self.b = retriever_b
        self.pool = pool
        self.rrf_k = rrf_k

    def fuse(self, query, pool):
        list_a = self.a.retrieve(query, pool)
        list_b = self.b.retrieve(query, pool)

        scores, docs = {}, {}
        for lst in (list_a, list_b):
            for d in lst:
                pmid = d["pmid"]
                docs[pmid] = d
                scores[pmid] = scores.get(pmid, 0) + 1 / (self.rrf_k + d["rank"])

        ordered = sorted(scores, key=lambda p: scores[p], reverse=True)
        out = []
        for rank, pmid in enumerate(ordered, 1):
            d = dict(docs[pmid])
            d["score"] = scores[pmid]
            d["rank"] = rank
            out.append(d)
        return out

    def retrieve(self, query, k):
        return self.fuse(query, self.pool)[:k]


class RerankedRetriever(BaseRetriever):
    """Takes a base retriever's top candidates and reorders them with a cross-encoder."""
    name = "hybrid_rerank"

    def __init__(self, base_retriever, model_name="ncbi/MedCPT-Cross-Encoder", pool=50):
        self.base = base_retriever
        self.pool = pool
        self.model = CrossEncoder(model_name)

    def retrieve(self, query, k):
        candidates = self.base.retrieve(query, self.pool)

        pairs = [(query, d["text"]) for d in candidates]
        scores = self.model.predict(pairs)

        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)[:k]

        out = []
        for rank, i in enumerate(order, 1):
            d = dict(candidates[i])
            d["score"] = float(scores[i])
            d["rank"] = rank
            out.append(d)
        return out