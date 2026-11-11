"""
run_experiment.py  –  Person 4 (Analysis)
==========================================
Runs all five retrieval strategies over every question in data/eval_set.json
and saves question-level results to results/retrieval_results.csv.

Usage (from the project root):
    python run_experiment.py

The script:
 - Reuses the existing retriever classes in retrieval/retrievers.py without
   modification.
 - Does NOT modify any existing data or retrieval files.
 - Measures per-question latency for each strategy.
 - Computes recall@1, recall@5, and reciprocal rank per question.
 - Saves a flat CSV with one row per (question × strategy) combination.

Statistical testing and charts are handled separately in analyse.py.
"""

import sys
import json
import time
import csv
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths – everything is resolved relative to this file so the script can be
# run from any working directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR     = PROJECT_ROOT / "data"
RETRIEVAL_DIR = PROJECT_ROOT / "retrieval"
RESULTS_DIR  = PROJECT_ROOT / "results"
CORPUS_PATH  = DATA_DIR / "corpus.json"
EVAL_PATH    = DATA_DIR / "eval_set.json"
CHROMA_PATH  = PROJECT_ROOT / "chroma_db"
OUTPUT_CSV   = RESULTS_DIR / "retrieval_results.csv"

# Add retrieval/ to sys.path so we can import retrievers.py
sys.path.insert(0, str(RETRIEVAL_DIR))

# ---------------------------------------------------------------------------
# Retrieval parameters (mirror what evaluate.py uses)
# ---------------------------------------------------------------------------
K = 5          # number of results to retrieve per query
POOL = 20      # candidate pool for reranking (same as evaluate.py)

# ---------------------------------------------------------------------------
# Step 0: verify pre-conditions
# ---------------------------------------------------------------------------
def verify_preconditions():
    """Check that required files and the vector store exist."""
    errors = []
    if not CORPUS_PATH.exists():
        errors.append(f"Corpus not found: {CORPUS_PATH}")
    if not EVAL_PATH.exists():
        errors.append(f"Eval set not found: {EVAL_PATH}")
    if not CHROMA_PATH.exists():
        errors.append(
            f"ChromaDB vector store not found at {CHROMA_PATH}.\n"
            "  Build it first by running:\n"
            "      python retrieval/build_index.py\n"
            "      python retrieval/build_index_medcpt.py\n"
            "  (from the project root)"
        )
    if errors:
        for e in errors:
            print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
    print("[OK] All required files and vector store found.")


# ---------------------------------------------------------------------------
# Step 1: load retrievers
# ---------------------------------------------------------------------------
def load_retrievers():
    """
    Import and instantiate all five retriever strategies.
    Uses relative paths that match what evaluate.py expects (retrieval/ as cwd).
    Returns a list of (name, retriever) tuples.
    """
    # Paths are relative to the retrieval/ directory (same convention as the
    # existing evaluate.py and retrievers.py which use "../data/corpus.json"
    # and "../chroma_db").
    corpus_rel  = str(DATA_DIR)        # absolute – retrievers accept abs paths
    chroma_rel  = str(CHROMA_PATH)

    # We pass absolute paths to avoid any cwd dependency.
    from retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankedRetriever

    print("Loading BM25 …", end=" ", flush=True)
    bm25 = BM25Retriever(corpus_path=str(CORPUS_PATH))
    print("done")

    print("Loading MiniLM …", end=" ", flush=True)
    minilm = DenseRetriever("all-MiniLM-L6-v2", "minilm", db_path=str(CHROMA_PATH))
    print("done")

    print("Loading MedCPT …", end=" ", flush=True)
    medcpt = DenseRetriever(
        "ncbi/MedCPT-Article-Encoder", "medcpt",
        db_path=str(CHROMA_PATH),
        query_model_name="ncbi/MedCPT-Query-Encoder",
    )
    print("done")

    print("Building Hybrid (BM25 + MedCPT) …", end=" ", flush=True)
    hybrid = HybridRetriever(bm25, medcpt)
    print("done")

    print("Building Hybrid+Rerank …", end=" ", flush=True)
    reranked = RerankedRetriever(hybrid, pool=POOL)
    print("done")

    return [
        ("bm25",         bm25),
        ("minilm",       minilm),
        ("medcpt",       medcpt),
        ("hybrid",       hybrid),
        ("hybrid_rerank", reranked),
    ]


# ---------------------------------------------------------------------------
# Step 2: metric helpers
# ---------------------------------------------------------------------------
def recall_at_k(retrieved_pmids: list, gold_pmids: set, k: int) -> int:
    """1 if any of the top-k retrieved PMIDs is in gold, else 0."""
    return int(any(p in gold_pmids for p in retrieved_pmids[:k]))


def reciprocal_rank(retrieved_pmids: list, gold_pmids: set) -> float:
    """1 / rank of the first relevant result, or 0 if none found."""
    for rank, pmid in enumerate(retrieved_pmids, 1):
        if pmid in gold_pmids:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# Step 3: run experiment
# ---------------------------------------------------------------------------
def run_experiment(eval_set: list, retrievers: list) -> list:
    """
    For every question × strategy pair, retrieve K documents and compute
    question-level metrics.  Returns a list of result dicts.
    """
    rows = []
    n_retrievers = len(retrievers)
    n_questions  = len(eval_set)

    for strat_idx, (strat_name, retriever) in enumerate(retrievers, 1):
        print(f"\n[{strat_idx}/{n_retrievers}] Strategy: {strat_name}")
        for q_idx, q in enumerate(eval_set, 1):
            qid        = q["qid"]
            question   = q["question"]
            qtype      = q["type"]
            gold_pmids = set(q["gold_pmids"])

            # ----- retrieve with latency measurement -----
            t_start = time.perf_counter()
            try:
                docs = retriever.retrieve(question, K)
            except Exception as exc:
                print(f"  [WARN] {strat_name} failed on {qid}: {exc}", file=sys.stderr)
                docs = []
            t_elapsed = time.perf_counter() - t_start

            retrieved_pmids = [d["pmid"] for d in docs]

            r1  = recall_at_k(retrieved_pmids, gold_pmids, 1)
            r5  = recall_at_k(retrieved_pmids, gold_pmids, 5)
            rr  = reciprocal_rank(retrieved_pmids, gold_pmids)

            rows.append({
                "qid":             qid,
                "question":        question,
                "type":            qtype,
                "strategy":        strat_name,
                "gold_pmids":      "|".join(sorted(gold_pmids)),
                "retrieved_pmids": "|".join(retrieved_pmids),
                "recall1":         r1,
                "recall5":         r5,
                "reciprocal_rank": round(rr, 6),
                "latency_s":       round(t_elapsed, 4),
            })

            if q_idx % 10 == 0 or q_idx == n_questions:
                print(f"  {q_idx}/{n_questions} questions done", flush=True)

    return rows


# ---------------------------------------------------------------------------
# Step 4: save results
# ---------------------------------------------------------------------------
def save_csv(rows: list, path: Path):
    """Write list-of-dicts to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "qid", "question", "type", "strategy",
        "gold_pmids", "retrieved_pmids",
        "recall1", "recall5", "reciprocal_rank", "latency_s",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[SAVED] {path}  ({len(rows)} rows)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("MedRAG  –  Person 4 (Analysis)  –  Retrieval Experiment")
    print("=" * 60)

    # 0. Pre-conditions
    verify_preconditions()

    # 1. Load eval set
    with open(EVAL_PATH, encoding="utf-8") as f:
        eval_set = json.load(f)
    print(f"\nLoaded {len(eval_set)} evaluation questions.")
    types = sorted({q["type"] for q in eval_set})
    print(f"Question types: {types}")

    # 2. Load retrievers  (errors are fatal – we do not silently skip)
    print("\nLoading retrieval strategies …")
    try:
        retrievers = load_retrievers()
    except Exception as exc:
        print(f"\n[FATAL] Could not load retrievers: {exc}", file=sys.stderr)
        raise

    # 3. Run experiment
    print(f"\nRunning experiment: {len(retrievers)} strategies × {len(eval_set)} questions …")
    rows = run_experiment(eval_set, retrievers)

    # 4. Save
    save_csv(rows, OUTPUT_CSV)

    # 5. Quick sanity print
    print("\nAggregate sanity check:")
    print(f"  Total rows: {len(rows)}")
    strat_counts = {}
    for r in rows:
        strat_counts[r["strategy"]] = strat_counts.get(r["strategy"], 0) + 1
    for name, cnt in strat_counts.items():
        avg_r5 = sum(r["recall5"] for r in rows if r["strategy"] == name) / cnt
        avg_mrr = sum(r["reciprocal_rank"] for r in rows if r["strategy"] == name) / cnt
        print(f"  {name:<20}  R@5={avg_r5:.3f}  MRR={avg_mrr:.3f}  ({cnt} questions)")

    print("\nDone. Run analyse.py next to generate charts and statistical tests.")


if __name__ == "__main__":
    main()
