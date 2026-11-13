
"""
MedRAG Generation Module

Runs five retrieval-based generation conditions and one
closed-book condition using Gemini.

Output: generation_results.jsonl
Cache: generation_cache.json
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

from prompts import build_rag_prompt, build_closed_book_prompt


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "eval_set.json"
CORPUS_PATH = ROOT / "data" / "corpus.json"
DB_PATH = ROOT / "chroma_db"

CACHE_PATH = ROOT / "generation_cache.json"
OUTPUT_PATH = ROOT / "generation_results.jsonl"

TOP_K = 5
MAX_RETRIES = 3

STRATEGIES = [
    "bm25",
    "minilm",
    "medcpt",
    "hybrid",
    "hybrid_rerank",
    "closed_book",
]


# --------------------------------------------------
# 2. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

def load_env():
    """Load key-value settings from the project's .env file."""

    env_path = ROOT / ".env"

    if not env_path.exists():
        raise FileNotFoundError(".env file not found.")

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        if key and key not in os.environ:
            os.environ[key] = value


# --------------------------------------------------
# 3. INITIALIZE GEMINI
# --------------------------------------------------

def initialize_openrouter():
    load_env()

    api_key = os.getenv("OPENROUTER_API_KEY")
    model_name = os.getenv("OPENROUTER_MODEL")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing from .env")

    if not model_name:
        raise ValueError("OPENROUTER_MODEL is missing from .env")

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1"
    )

    return client, model_name


# --------------------------------------------------
# 4. INITIALIZE RETRIEVERS
# --------------------------------------------------

def initialize_retrievers():
    """Initialize all five existing retrieval strategies."""

    sys.path.insert(0, str(ROOT / "retrieval"))

    from retrievers import (
        BM25Retriever,
        DenseRetriever,
        HybridRetriever,
        RerankedRetriever,
    )

    bm25 = BM25Retriever(
        corpus_path=str(CORPUS_PATH)
    )

    minilm = DenseRetriever(
        "all-MiniLM-L6-v2",
        "minilm",
        db_path=str(DB_PATH),
    )

    medcpt = DenseRetriever(
        "ncbi/MedCPT-Article-Encoder",
        "medcpt",
        db_path=str(DB_PATH),
        query_model_name="ncbi/MedCPT-Query-Encoder",
    )

    hybrid = HybridRetriever(bm25, medcpt)

    reranked = RerankedRetriever(
        hybrid,
        pool=20,
    )

    return {
        "bm25": bm25,
        "minilm": minilm,
        "medcpt": medcpt,
        "hybrid": hybrid,
        "hybrid_rerank": reranked,
    }


# --------------------------------------------------
# 5. LOAD EVALUATION QUESTIONS
# --------------------------------------------------

def load_questions():
    with open(DATA_PATH, encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# 6. DISK CACHE
# --------------------------------------------------

def load_cache():
    if CACHE_PATH.exists():
        with open(CACHE_PATH, encoding="utf-8") as file:
            return json.load(file)

    return {}


def save_cache(cache):
    temp_path = CACHE_PATH.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2, ensure_ascii=False)

    temp_path.replace(CACHE_PATH)


def make_cache_key(strategy, qid, model_version):
    raw_key = f"{strategy}|{qid}|{model_version}"

    return hashlib.sha256(
        raw_key.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# 7. GEMINI API WITH RETRIES
# --------------------------------------------------


def generate_answer(client, model_name, prompt):
    """
    Generate an answer using OpenRouter with retry handling.
    """

    for attempt in range(MAX_RETRIES):
        try:
            start = time.perf_counter()

            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0,
            )

            latency_ms = (
                time.perf_counter() - start
            ) * 1000

            answer = response.choices[0].message.content

            if not answer or not answer.strip():
                raise ValueError("OpenRouter returned an empty response.")

            return answer.strip(), latency_ms

        except Exception as error:
            error_message = str(error).lower()

            retryable = any(
                term in error_message
                for term in [
                    "429",
                    "500",
                    "502",
                    "503",
                    "504",
                    "rate limit",
                    "timeout",
                    "temporarily unavailable",
                    "server error",
                ]
            )

            if not retryable or attempt == MAX_RETRIES - 1:
                raise

            wait_seconds = 2 ** attempt

            print(
                f"Temporary OpenRouter API error. "
                f"Retrying in {wait_seconds} seconds..."
            )

            time.sleep(wait_seconds)



# --------------------------------------------------
# 8. GENERATION FOR ONE QUESTION
# --------------------------------------------------

def process_question(
    question_data,
    strategy,
    retrievers,
    client,
    model_name,
    cache,
    k=TOP_K,
):
    qid = question_data["qid"]
    question = question_data["question"]

    cache_key = make_cache_key(
        strategy,
        qid,
        model_name,
    )

    # Return cached answer if available.
    if cache_key in cache:
        print(f"Cache hit: {qid} | {strategy}")

        return cache[cache_key]

    # Closed-book condition: no retrieval.
    if strategy == "closed_book":
        documents = []
        prompt = build_closed_book_prompt(question)

    else:
        documents = retrievers[strategy].retrieve(
            question,
            k,
        )

        prompt = build_rag_prompt(
            question,
            documents,
        )

    answer, latency_ms = generate_answer(
        client,
        model_name,
        prompt,
    )

    result = {
        "qid": qid,
        "strategy": strategy,
        "question": question,
        "retrieved_pmids": [
            str(doc["pmid"]) for doc in documents
        ],
        "answer": answer,
        "latency_ms": round(latency_ms, 2),
        "model_version": model_name,
    }

    cache[cache_key] = result

    save_cache(cache)

    return result


# --------------------------------------------------
# 9. RUN THE EXPERIMENT
# --------------------------------------------------

def run_experiment(
    strategies=None,
    limit=None,
    k=TOP_K,
):
    client, model_name = initialize_openrouter()

    questions = load_questions()

    if limit:
        questions = questions[:limit]

    if strategies is None:
        strategies = STRATEGIES

    unknown = set(strategies) - set(STRATEGIES)

    if unknown:
        raise ValueError(
            f"Unknown strategies: {sorted(unknown)}"
        )

    if not DB_PATH.exists() and any(
        s != "closed_book" for s in strategies
    ):
        raise FileNotFoundError(
            "ChromaDB indexes are missing. Build them first."
        )

    needs_retrieval = any(
        s != "closed_book" for s in strategies
    )

    retrievers = (
        initialize_retrievers()
        if needs_retrieval
        else {}
    )

    cache = load_cache()
    results = []

    total = len(questions) * len(strategies)

    print(f"\nModel: {model_name}")
    print(f"Questions: {len(questions)}")
    print(f"Strategies: {strategies}")
    print(f"Expected generation rows: {total}\n")

    for strategy in strategies:

        for question_data in questions:

            qid = question_data["qid"]

            print(
                f"Processing {qid} | {strategy}"
            )

            try:
                result = process_question(
                    question_data,
                    strategy,
                    retrievers,
                    client,
                    model_name,
                    cache,
                    k,
                )

                results.append(result)

            except Exception as error:
                print(
                    f"Failed: {qid} | {strategy} | {error}"
                )

                # Continue with other questions.
                continue

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        for result in results:
            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                ) + "\n"
            )

    print("\nGeneration completed.")
    print(f"Successful rows: {len(results)}")
    print(f"Expected rows: {total}")
    print(f"Results saved to: {OUTPUT_PATH}")
    print(f"Cache saved to: {CACHE_PATH}")


# --------------------------------------------------
# 10. COMMAND LINE ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MedRAG answer generation"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of evaluation questions to process.",
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGIES,
        default=STRATEGIES,
        help="Generation strategies to run.",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=TOP_K,
        help="Number of abstracts to retrieve.",
    )

    args = parser.parse_args()

    run_experiment(
        strategies=args.strategies,
        limit=args.limit,
        k=args.k,
    )
