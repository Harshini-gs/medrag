"""
analyse.py  –  Person 4 (Analysis)
====================================
Reads results/retrieval_results.csv (produced by run_experiment.py) and:

  1. Computes aggregate metrics (Recall@1, Recall@5, MRR) per strategy.
  2. Breaks performance down by question type.
  3. Runs Friedman + Wilcoxon signed-rank paired tests (appropriate because
     the same questions are evaluated by all strategies).
  4. Performs error analysis (all-fail, partial-fail, single-winner).
  5. Saves results/summary.csv and results/error_analysis.csv.
  6. Generates four research-style charts under results/charts/.

Statistical testing rationale
-------------------------------
We use the *Friedman test* (non-parametric equivalent of one-way repeated-
measures ANOVA) to test whether any strategy differs significantly from the
others.  If the Friedman test is significant (p < 0.05) we follow up with
pairwise *Wilcoxon signed-rank tests* (non-parametric paired test).  Both
tests are appropriate here because:
  - The same 60 questions are evaluated by all 5 strategies (paired/repeated
    measures design).
  - The outcome (recall@5, 0 or 1) is not normally distributed.
  - Wilcoxon signed-rank does not assume normality.

We apply Holm–Bonferroni correction to the pairwise p-values to control the
family-wise error rate.

Usage (from project root):
    python analyse.py
"""

import sys
import os
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – works on all systems
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
from itertools import combinations

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR  = PROJECT_ROOT / "results"
CHARTS_DIR   = RESULTS_DIR / "charts"
INPUT_CSV    = RESULTS_DIR / "retrieval_results.csv"
SUMMARY_CSV  = RESULTS_DIR / "summary.csv"
ERROR_CSV    = RESULTS_DIR / "error_analysis.csv"

# ---------------------------------------------------------------------------
# Matplotlib style – clean, publication-ready
# ---------------------------------------------------------------------------
STRATEGY_ORDER  = ["bm25", "minilm", "medcpt", "hybrid", "hybrid_rerank"]
STRATEGY_LABELS = {
    "bm25":          "BM25",
    "minilm":        "MiniLM",
    "medcpt":        "MedCPT",
    "hybrid":        "Hybrid\n(BM25+MedCPT)",
    "hybrid_rerank": "Hybrid\n+Rerank",
}

PALETTE = {
    "bm25":          "#4C72B0",
    "minilm":        "#55A868",
    "medcpt":        "#C44E52",
    "hybrid":        "#8172B2",
    "hybrid_rerank": "#CCB974",
}

plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.edgecolor":    "#333333",
    "axes.labelcolor":   "#333333",
    "xtick.color":       "#333333",
    "ytick.color":       "#333333",
    "text.color":        "#333333",
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
})


# ===========================================================================
# Data loading & validation
# ===========================================================================
def load_data() -> pd.DataFrame:
    if not INPUT_CSV.exists():
        print(
            f"[ERROR] {INPUT_CSV} not found.\n"
            "  Run run_experiment.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    df = pd.read_csv(INPUT_CSV, dtype={
        "recall1": float, "recall5": float, "reciprocal_rank": float,
    })
    expected_cols = {
        "qid", "question", "type", "strategy",
        "gold_pmids", "retrieved_pmids",
        "recall1", "recall5", "reciprocal_rank",
    }
    missing = expected_cols - set(df.columns)
    if missing:
        print(f"[ERROR] CSV is missing columns: {missing}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(df)} rows, {df['strategy'].nunique()} strategies, "
          f"{df['qid'].nunique()} questions.")
    return df


# ===========================================================================
# 1. Aggregate metrics
# ===========================================================================
def compute_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Recall@1, Recall@5, MRR and mean latency per strategy."""
    agg = (
        df.groupby("strategy")
          .agg(
              recall1       = ("recall1",         "mean"),
              recall5       = ("recall5",         "mean"),
              mrr           = ("reciprocal_rank", "mean"),
              n_questions   = ("qid",             "count"),
              mean_latency_s= ("latency_s",       "mean") if "latency_s" in df.columns else ("recall1", "count"),
          )
          .reset_index()
    )
    if "latency_s" not in df.columns:
        agg["mean_latency_s"] = float("nan")
    # Reorder rows
    order = {s: i for i, s in enumerate(STRATEGY_ORDER)}
    agg["_order"] = agg["strategy"].map(lambda s: order.get(s, 99))
    agg = agg.sort_values("_order").drop(columns="_order").reset_index(drop=True)
    return agg


def compute_by_type(df: pd.DataFrame) -> pd.DataFrame:
    """Recall@5 and MRR per strategy × question type."""
    by_type = (
        df.groupby(["strategy", "type"])
          .agg(recall5=("recall5", "mean"), mrr=("reciprocal_rank", "mean"),
               n=("qid", "count"))
          .reset_index()
    )
    return by_type


# ===========================================================================
# 2. Statistical testing
# ===========================================================================
def run_statistical_tests(df: pd.DataFrame) -> dict:
    """
    Friedman test across all strategies, then pairwise Wilcoxon signed-rank
    tests with Holm–Bonferroni correction.
    Returns a dict with keys: 'friedman', 'pairwise'.
    """
    strategies = [s for s in STRATEGY_ORDER if s in df["strategy"].unique()]

    # Build a matrix: rows = questions (sorted by qid), cols = strategies
    pivot = (
        df.pivot_table(index="qid", columns="strategy", values="recall5")
          .reindex(columns=strategies)
          .sort_index()
    )

    # Friedman test
    friedman_stat, friedman_p = stats.friedmanchisquare(
        *[pivot[s].values for s in strategies]
    )

    # Pairwise Wilcoxon signed-rank tests
    pairs = list(combinations(strategies, 2))
    pair_results = []
    for s1, s2 in pairs:
        x = pivot[s1].values
        y = pivot[s2].values
        # Use zero_method="wilcox" (standard); if all diffs = 0, p=1.0
        try:
            stat, p = stats.wilcoxon(x, y, zero_method="wilcox",
                                     alternative="two-sided")
        except ValueError:
            # All differences are zero
            stat, p = 0.0, 1.0
        pair_results.append({"s1": s1, "s2": s2, "wilcoxon_stat": stat, "p_raw": p})

    pairwise_df = pd.DataFrame(pair_results)

    # Holm–Bonferroni correction
    n_tests = len(pairwise_df)
    sorted_idx = pairwise_df["p_raw"].argsort().values
    p_adj = np.ones(n_tests)
    for rank_i, orig_idx in enumerate(sorted_idx):
        p_adj[orig_idx] = min(1.0, pairwise_df.loc[orig_idx, "p_raw"] * (n_tests - rank_i))
    # Enforce monotonicity (Holm)
    for i in range(len(sorted_idx) - 1, 0, -1):
        p_adj[sorted_idx[i - 1]] = min(p_adj[sorted_idx[i - 1]], p_adj[sorted_idx[i]])

    pairwise_df["p_adjusted"] = p_adj
    pairwise_df["significant_at_0.05"] = pairwise_df["p_adjusted"] < 0.05

    return {
        "friedman_stat": friedman_stat,
        "friedman_p":    friedman_p,
        "pairwise":      pairwise_df,
        "strategies":    strategies,
    }


# ===========================================================================
# 3. Error analysis
# ===========================================================================
def run_error_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each question, classify its outcome across all strategies:
      - all_fail:      every strategy has recall5 = 0
      - all_succeed:   every strategy has recall5 = 1
      - partial_fail:  some strategies fail, some succeed
      - solo_winner:   exactly one strategy succeeds

    Also identifies which strategy(ies) succeed per question.
    """
    strategies = [s for s in STRATEGY_ORDER if s in df["strategy"].unique()]
    pivot = df.pivot_table(index="qid", columns="strategy", values="recall5").reindex(columns=strategies)

    # Also keep question metadata
    meta = df[["qid", "question", "type"]].drop_duplicates("qid").set_index("qid")
    pivot = pivot.join(meta)

    results = []
    for qid, row in pivot.iterrows():
        strat_scores = {s: row[s] for s in strategies}
        successes    = [s for s, v in strat_scores.items() if v == 1]
        n_succ       = len(successes)

        if n_succ == 0:
            category = "all_fail"
        elif n_succ == len(strategies):
            category = "all_succeed"
        elif n_succ == 1:
            category = "solo_winner"
        else:
            category = "partial_fail"

        results.append({
            "qid":           qid,
            "question":      row["question"],
            "type":          row["type"],
            "category":      category,
            "n_successes":   n_succ,
            "succeeding_strategies": "|".join(successes),
            **{s: int(strat_scores[s]) for s in strategies},
        })

    return pd.DataFrame(results).sort_values(["category", "qid"]).reset_index(drop=True)


# ===========================================================================
# 4. Charts
# ===========================================================================
def _strategy_labels(strategies):
    return [STRATEGY_LABELS.get(s, s) for s in strategies]


def _strategy_colors(strategies):
    return [PALETTE.get(s, "#888888") for s in strategies]


def _add_value_labels(ax, bars, fmt="{:.2f}"):
    """Add text labels on top of bar chart bars."""
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.005,
            fmt.format(h),
            ha="center", va="bottom", fontsize=8.5, color="#333333",
        )


def chart_recall_comparison(agg: pd.DataFrame, out_path: Path):
    """Side-by-side Recall@1 and Recall@5 for all strategies."""
    strategies = [s for s in STRATEGY_ORDER if s in agg["strategy"].values]
    r1 = [float(agg.loc[agg["strategy"] == s, "recall1"].iloc[0]) for s in strategies]
    r5 = [float(agg.loc[agg["strategy"] == s, "recall5"].iloc[0]) for s in strategies]

    x     = np.arange(len(strategies))
    width = 0.35
    colors = _strategy_colors(strategies)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, r1, width, label="Recall@1",
                   color=colors, alpha=0.70, edgecolor="white", linewidth=0.8)
    bars2 = ax.bar(x + width / 2, r5, width, label="Recall@5",
                   color=colors, alpha=1.00, edgecolor="white", linewidth=0.8)

    _add_value_labels(ax, bars1)
    _add_value_labels(ax, bars2)

    ax.set_xticks(x)
    ax.set_xticklabels(_strategy_labels(strategies), fontsize=10)
    ax.set_ylabel("Recall", fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_title("Recall@1 and Recall@5 by Retrieval Strategy", fontsize=13, pad=12)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [CHART] {out_path}")


def chart_mrr_comparison(agg: pd.DataFrame, out_path: Path):
    """Bar chart of MRR per strategy with 95 % bootstrap CI."""
    strategies = [s for s in STRATEGY_ORDER if s in agg["strategy"].values]
    mrr_vals = [float(agg.loc[agg["strategy"] == s, "mrr"].iloc[0]) for s in strategies]
    colors     = _strategy_colors(strategies)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        range(len(strategies)), mrr_vals,
        color=colors, edgecolor="white", linewidth=0.8, width=0.55,
    )
    _add_value_labels(ax, bars)
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels(_strategy_labels(strategies), fontsize=10)
    ax.set_ylabel("Mean Reciprocal Rank (MRR)", fontsize=11)
    ax.set_ylim(0, min(1.0, max(mrr_vals) * 1.25))
    ax.set_title("Mean Reciprocal Rank by Retrieval Strategy", fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [CHART] {out_path}")


def chart_question_type_comparison(by_type: pd.DataFrame, out_path: Path):
    """Grouped bar chart: Recall@5 per question type per strategy."""
    strategies = [s for s in STRATEGY_ORDER if s in by_type["strategy"].unique()]
    q_types    = sorted(by_type["type"].unique())

    n_types    = len(q_types)
    n_strat    = len(strategies)
    width      = 0.15
    x          = np.arange(n_types)

    fig, ax = plt.subplots(figsize=(12, 5))

    for i, strat in enumerate(strategies):
        sub = by_type[by_type["strategy"] == strat].set_index("type")
        vals = [float(sub.loc[t, "recall5"]) if t in sub.index else 0.0 for t in q_types]
        offset = (i - n_strat / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=STRATEGY_LABELS.get(strat, strat),
            color=PALETTE.get(strat, "#888"),
            edgecolor="white", linewidth=0.6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([t.capitalize() for t in q_types], fontsize=10)
    ax.set_ylabel("Recall@5", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_title("Recall@5 by Question Type and Strategy", fontsize=13, pad=12)
    ax.legend(fontsize=9, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [CHART] {out_path}")


def chart_error_analysis(error_df: pd.DataFrame, agg: pd.DataFrame, out_path: Path):
    """
    Two-panel figure:
      Left:  Stacked bar of error categories per question type.
      Right: Per-strategy failure counts (questions with recall5=0).
    """
    strategies = [s for s in STRATEGY_ORDER if s in agg["strategy"].values]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Left panel: failure category by question type ---
    cat_order  = ["all_fail", "partial_fail", "solo_winner", "all_succeed"]
    cat_colors = {
        "all_fail":    "#C44E52",
        "partial_fail":"#CCB974",
        "solo_winner": "#4C72B0",
        "all_succeed": "#55A868",
    }
    cat_labels = {
        "all_fail":    "All strategies fail",
        "partial_fail":"Partial failure",
        "solo_winner": "Solo winner",
        "all_succeed": "All succeed",
    }
    q_types = sorted(error_df["type"].unique())
    bottoms = np.zeros(len(q_types))
    for cat in cat_order:
        counts = [
            ((error_df["type"] == t) & (error_df["category"] == cat)).sum()
            for t in q_types
        ]
        ax1.bar(q_types, counts, bottom=bottoms,
                color=cat_colors[cat], label=cat_labels[cat], width=0.5)
        bottoms += np.array(counts)

    ax1.set_title("Outcome Category by Question Type", fontsize=12, pad=10)
    ax1.set_ylabel("Number of Questions", fontsize=11)
    ax1.set_xticklabels([t.capitalize() for t in q_types], fontsize=9)
    ax1.legend(fontsize=8.5, loc="upper right")

    # --- Right panel: failure count per strategy ---
    fail_counts = []
    for s in strategies:
        col = s if s in error_df.columns else None
        if col:
            fail_counts.append((error_df[col] == 0).sum())
        else:
            fail_counts.append(0)

    bars = ax2.bar(
        range(len(strategies)), fail_counts,
        color=_strategy_colors(strategies), edgecolor="white", width=0.55,
    )
    for bar, v in zip(bars, fail_counts):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3, str(v),
                 ha="center", va="bottom", fontsize=9)

    ax2.set_xticks(range(len(strategies)))
    ax2.set_xticklabels(_strategy_labels(strategies), fontsize=9)
    ax2.set_ylabel("Number of Failed Questions (Recall@5 = 0)", fontsize=10)
    ax2.set_title("Failure Count per Strategy", fontsize=12, pad=10)

    fig.suptitle("Error Analysis", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [CHART] {out_path}")


# ===========================================================================
# 5. Save summary CSV
# ===========================================================================
def save_summary(agg: pd.DataFrame, by_type: pd.DataFrame, stats_results: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Main aggregate table
    agg_out = agg[["strategy", "recall1", "recall5", "mrr", "n_questions", "mean_latency_s"]].copy()
    agg_out.to_csv(SUMMARY_CSV, index=False, float_format="%.4f")
    print(f"  [SAVED] {SUMMARY_CSV}")

    # Pivot table: recall5 by type
    pivot = by_type.pivot_table(index="strategy", columns="type", values="recall5")
    pivot_path = RESULTS_DIR / "recall5_by_type.csv"
    pivot.to_csv(pivot_path, float_format="%.4f")
    print(f"  [SAVED] {pivot_path}")

    # Statistical test results
    stats_path = RESULTS_DIR / "statistical_tests.csv"
    pw = stats_results["pairwise"].copy()
    pw["wilcoxon_stat"]     = pw["wilcoxon_stat"].round(4)
    pw["p_raw"]             = pw["p_raw"].round(6)
    pw["p_adjusted"]        = pw["p_adjusted"].round(6)
    pw.to_csv(stats_path, index=False)
    print(f"  [SAVED] {stats_path}")


# ===========================================================================
# Main
# ===========================================================================
def main():
    print("=" * 60)
    print("MedRAG  –  Person 4 (Analysis)  –  analyse.py")
    print("=" * 60)

    # Load data
    df = load_data()

    # 1. Aggregate metrics
    print("\n--- 1. Aggregate Metrics ---")
    agg = compute_aggregate(df)
    print(agg[["strategy", "recall1", "recall5", "mrr"]].to_string(index=False))

    # 2. By question type
    print("\n--- 2. Performance by Question Type ---")
    by_type = compute_by_type(df)
    pivot_display = by_type.pivot_table(
        index="strategy", columns="type", values="recall5"
    ).reindex(index=[s for s in STRATEGY_ORDER if s in by_type["strategy"].unique()])
    print(pivot_display.round(3).to_string())

    # 3. Statistical tests
    print("\n--- 3. Statistical Tests (Friedman + Wilcoxon + Holm–Bonferroni) ---")
    stats_results = run_statistical_tests(df)
    print(f"Friedman test  χ²={stats_results['friedman_stat']:.4f}  "
          f"p={stats_results['friedman_p']:.6f}")
    if stats_results["friedman_p"] < 0.05:
        print("→ Significant difference detected among strategies (p < 0.05).")
        print("  Pairwise Wilcoxon (Holm–Bonferroni corrected):")
    else:
        print("→ No significant overall difference (p ≥ 0.05). "
              "Pairwise tests are reported for reference but should not be "
              "used to claim significance.")
    print(stats_results["pairwise"][
        ["s1", "s2", "wilcoxon_stat", "p_raw", "p_adjusted", "significant_at_0.05"]
    ].to_string(index=False))

    # 4. Error analysis
    print("\n--- 4. Error Analysis ---")
    error_df = run_error_analysis(df)
    cat_counts = error_df["category"].value_counts()
    for cat, cnt in cat_counts.items():
        print(f"  {cat:<20}: {cnt}")

    all_fail_q = error_df[error_df["category"] == "all_fail"][["qid", "question", "type"]]
    if not all_fail_q.empty:
        print("\n  Questions where ALL strategies fail:")
        for _, row in all_fail_q.iterrows():
            print(f"    [{row['type']}] {row['qid']}: {row['question'][:80]}")

    # 5. Save CSV files
    print("\n--- 5. Saving CSV Files ---")
    save_summary(agg, by_type, stats_results)
    error_path = ERROR_CSV
    error_df.to_csv(error_path, index=False)
    print(f"  [SAVED] {error_path}")

    # 6. Charts
    print("\n--- 6. Generating Charts ---")
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    chart_recall_comparison(agg, CHARTS_DIR / "recall_comparison.png")
    chart_mrr_comparison(agg, CHARTS_DIR / "mrr_comparison.png")
    chart_question_type_comparison(by_type, CHARTS_DIR / "question_type_comparison.png")
    chart_error_analysis(error_df, agg, CHARTS_DIR / "error_analysis.png")

    print("\n" + "=" * 60)
    print("Analysis complete.")
    print(f"  Summary CSV   : {SUMMARY_CSV}")
    print(f"  Error CSV     : {ERROR_CSV}")
    print(f"  Charts        : {CHARTS_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
