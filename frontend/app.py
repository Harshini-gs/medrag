
import csv
import hashlib
import html
import io
import json
import sys
from pathlib import Path
from urllib.parse import quote

import chromadb
import altair as alt
import pandas as pd
import streamlit as st

# --------------------------------------------------
# Paths and retrieval
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "corpus.json"
RETRIEVAL_PATH = ROOT_DIR / "retrieval"

sys.path.insert(0, str(RETRIEVAL_PATH))

from retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankedRetriever,
)

CHROMA_PATH = ROOT_DIR / "chroma_db"
EVAL_PATH = ROOT_DIR / "data" / "eval_set.json"
RESULTS_PATH = ROOT_DIR / "results"
ANALYSIS_REPORTS = {
    "Summary metrics": RESULTS_PATH / "summary.csv",
    "Question-level retrieval results": RESULTS_PATH / "retrieval_results.csv",
    "Recall@5 by question type": RESULTS_PATH / "recall5_by_type.csv",
    "Statistical tests": RESULTS_PATH / "statistical_tests.csv",
    "Error analysis": RESULTS_PATH / "error_analysis.csv",
}
ANALYSIS_CHARTS = (
    (
        "Recall comparison",
        "recall_comparison.png",
        "Recall@1 and Recall@5 hit rates across the retrieval strategies.",
    ),
    (
        "MRR comparison",
        "mrr_comparison.png",
        "Mean reciprocal rank summarizes how highly the first relevant result is ranked.",
    ),
    (
        "Question-type comparison",
        "question_type_comparison.png",
        "Recall@5 is broken down by the question categories in the evaluation set.",
    ),
    (
        "Error analysis",
        "error_analysis.png",
        "Question outcome categories and per-strategy Recall@5 failures.",
    ),
)

STRATEGIES = (
    ("BM25", "bm25"),
    ("MiniLM", "minilm"),
    ("MedCPT", "medcpt"),
    ("Hybrid", "hybrid"),
    ("Hybrid + Rerank", "hybrid_rerank"),
)


st.set_page_config(
    page_title="MedRAG | Literature Search",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_bm25_retriever():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Corpus not found: {DATA_PATH}")
    return BM25Retriever(corpus_path=str(DATA_PATH))


@st.cache_resource
def load_minilm_retriever():
    return DenseRetriever(
        "all-MiniLM-L6-v2",
        "minilm",
        db_path=str(CHROMA_PATH),
    )


@st.cache_resource
def load_medcpt_retriever():
    return DenseRetriever(
        "ncbi/MedCPT-Article-Encoder",
        "medcpt",
        db_path=str(CHROMA_PATH),
        query_model_name="ncbi/MedCPT-Query-Encoder",
    )


@st.cache_resource
def load_hybrid_retriever():
    return HybridRetriever(load_bm25_retriever(), load_medcpt_retriever())


@st.cache_resource
def load_reranked_retriever():
    return RerankedRetriever(load_hybrid_retriever(), pool=20)


@st.cache_data
def load_evaluation_questions():
    if not EVAL_PATH.is_file():
        return [], f"Evaluation dataset not found: {EVAL_PATH}"

    try:
        with EVAL_PATH.open(encoding="utf-8") as evaluation_file:
            raw_questions = json.load(evaluation_file)
    except (OSError, json.JSONDecodeError) as error:
        return [], f"Could not load evaluation dataset: {error}"

    if not isinstance(raw_questions, list):
        return [], "Evaluation dataset must contain a list of questions."

    questions = []
    for entry in raw_questions:
        if not isinstance(entry, dict):
            continue
        qid = entry.get("qid")
        question = entry.get("question")
        gold_pmids = entry.get("gold_pmids")
        if (
            isinstance(qid, str)
            and isinstance(question, str)
            and isinstance(gold_pmids, list)
            and all(isinstance(pmid, (str, int)) for pmid in gold_pmids)
        ):
            questions.append({
                "qid": qid,
                "question": question,
                "gold_pmids": [str(pmid) for pmid in gold_pmids],
            })
    return questions, None


def detect_strategy_availability():
    availability = {
        "BM25": {
            "available": DATA_PATH.is_file(),
            "reason": (
                "" if DATA_PATH.is_file()
                else f"Corpus not found: {DATA_PATH}"
            ),
        },
        "MiniLM": {"available": False, "reason": ""},
        "MedCPT": {"available": False, "reason": ""},
        "Hybrid": {"available": False, "reason": ""},
        "Hybrid + Rerank": {"available": False, "reason": ""},
    }

    if not CHROMA_PATH.is_dir():
        reason = "Chroma index directory is missing."
        availability["MiniLM"]["reason"] = reason
        availability["MedCPT"]["reason"] = reason
    else:
        try:
            client = chromadb.PersistentClient(path=str(CHROMA_PATH))
            collection_names = {
                collection.name
                if hasattr(collection, "name")
                else str(collection)
                for collection in client.list_collections()
            }
            for name in ("MiniLM", "MedCPT"):
                collection_name = name.casefold()
                if collection_name in collection_names:
                    availability[name]["available"] = True
                else:
                    availability[name]["reason"] = (
                        f"The {collection_name} collection is missing."
                    )
        except Exception as error:
            reason = f"Could not inspect Chroma collections: {error}"
            availability["MiniLM"]["reason"] = reason
            availability["MedCPT"]["reason"] = reason

    hybrid_available = (
        availability["BM25"]["available"]
        and availability["MedCPT"]["available"]
    )
    availability["Hybrid"]["available"] = hybrid_available
    if not hybrid_available:
        missing = [
            name for name in ("BM25", "MedCPT")
            if not availability[name]["available"]
        ]
        availability["Hybrid"]["reason"] = (
            f"Requires available {' and '.join(missing)} retrieval."
        )

    if not hybrid_available:
        availability["Hybrid + Rerank"]["reason"] = (
            "Requires available Hybrid retrieval and an initialized "
            "cross-encoder."
        )
    elif st.session_state.get("reranker_initialization_error"):
        availability["Hybrid + Rerank"]["reason"] = (
            "Cross-encoder initialization failed: "
            f"{st.session_state.reranker_initialization_error}"
        )
    elif st.session_state.get("reranker_initialized"):
        availability["Hybrid + Rerank"]["available"] = True
    else:
        availability["Hybrid + Rerank"]["reason"] = (
            "Cross-encoder availability is checked on the first search."
        )
    return availability


def strategy_availability_label(strategy_name, availability):
    status = availability[strategy_name]
    if status["available"]:
        return "Available"
    if (
        strategy_name == "Hybrid + Rerank"
        and availability["Hybrid"]["available"]
        and not st.session_state.get("reranker_initialization_error")
    ):
        return "Not verified"
    return "Unavailable"


def populate_evaluation_query():
    if not st.session_state.get("evaluation_mode"):
        return
    selected_qid = st.session_state.get("evaluation_question_id")
    question = next(
        (
            entry["question"]
            for entry in st.session_state.get("evaluation_questions", [])
            if entry["qid"] == selected_qid
        ),
        None,
    )
    if question is not None:
        st.session_state.research_query = question


def open_abstract_dialog(title, pmid, abstract):
    st.session_state.active_abstract = {
        "title": title,
        "pmid": pmid,
        "abstract": abstract,
    }


def close_abstract_dialog():
    st.session_state.active_abstract = None


@st.dialog("Full abstract", width="large", on_dismiss=close_abstract_dialog)
def render_abstract_dialog():
    selected_abstract = st.session_state.get("active_abstract")
    if not selected_abstract:
        return

    st.markdown(f"### {html.escape(selected_abstract['title'])}")
    if selected_abstract["pmid"]:
        st.caption(f"PMID: {html.escape(selected_abstract['pmid'])}")
    abstract_html = html.escape(
        selected_abstract["abstract"] or "No abstract available."
    ).replace("\n", "<br>")
    st.markdown(
        '<div class="abstract-dialog-text">'
        f'{abstract_html}'
        '</div>',
        unsafe_allow_html=True,
    )
    if st.button("Close", key="close_abstract_dialog"):
        close_abstract_dialog()
        st.rerun(scope="app")


def decrease_max_results():
    st.session_state.max_results = max(1, st.session_state.max_results - 1)


def increase_max_results():
    st.session_state.max_results = min(10, st.session_state.max_results + 1)


def run_history_query(query):
    st.session_state.research_query = query
    st.session_state.pending_history_search = query


def delete_history_query(query):
    st.session_state.search_history = [
        recent_query
        for recent_query in st.session_state.search_history
        if recent_query != query
    ]


def clear_search_history():
    st.session_state.search_history = []


def clear_search_results():
    st.session_state.last_search_query = ""
    st.session_state.last_search_results = {}
    st.session_state.last_search_top_k = 0
    st.session_state.last_search_gold_pmids = []
    st.session_state.last_search_eval_qid = ""


def evaluation_verdicts(
    results_by_strategy,
    errors_by_strategy,
    availability,
    evaluation,
    last_search_query,
    last_search_eval_qid,
    last_search_top_k,
    top_k,
):
    results_match_evaluation = bool(
        evaluation
        and last_search_eval_qid == evaluation["qid"]
        and last_search_query == evaluation["question"]
    )
    gold_pmids = (
        {str(pmid) for pmid in evaluation["gold_pmids"]}
        if evaluation
        else set()
    )
    verdicts = {}

    for strategy_name, _ in STRATEGIES:
        strategy_available = availability[strategy_name]["available"]
        reranker_pending = (
            strategy_name == "Hybrid + Rerank"
            and availability["Hybrid"]["available"]
            and not st.session_state.get("reranker_initialization_error")
            and not st.session_state.get("reranker_initialized")
        )

        if not strategy_available and not reranker_pending:
            verdicts[strategy_name] = "unavailable"
            continue
        if not results_match_evaluation:
            verdicts[strategy_name] = "pending"
            continue
        if strategy_name in errors_by_strategy:
            verdicts[strategy_name] = "unavailable"
            continue
        if strategy_name not in results_by_strategy:
            verdicts[strategy_name] = "pending"
            continue

        documents = results_by_strategy[strategy_name]
        inspected_count = min(top_k, len(documents))
        if any(
            str(document.get("pmid", "")) in gold_pmids
            for document in documents[:inspected_count]
        ):
            verdicts[strategy_name] = "correct"
        elif len(documents) < top_k and top_k != last_search_top_k:
            verdicts[strategy_name] = "pending"
        else:
            verdicts[strategy_name] = "incorrect"

    return verdicts


def render_evaluation_verdict_strip(verdicts, top_k):
    verdict_details = {
        "correct": ("✓", "Correct", "correct"),
        "incorrect": ("✗", "Incorrect", "incorrect"),
        "unavailable": ("—", "Unavailable", "neutral"),
        "pending": ("…", "Pending", "neutral"),
    }
    items = []
    for strategy_name, _ in STRATEGIES:
        verdict = verdicts[strategy_name]
        icon, label, style = verdict_details[verdict]
        items.append(
            f'<span class="evaluation-verdict-item" '
            f'aria-label="{html.escape(strategy_name)}: {label}">'
            f'<span class="evaluation-verdict-name">'
            f'{html.escape(strategy_name)}</span>'
            f'<span class="evaluation-verdict-icon {style}">'
            f'{icon}</span>'
            f'<span class="evaluation-verdict-status {style}">'
            f'{label}</span></span>'
        )

    st.markdown(
        f'<div class="evaluation-verdict-strip" '
        f'aria-label="Evaluation Verdict, Top {top_k}">'
        f'<span class="evaluation-verdict-heading">'
        f'Evaluation Verdict · Top {top_k}</span>'
        f'{"".join(items)}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "A strategy is marked correct if it retrieves at least one Gold PMID "
        "within the selected top-k results."
    )


def add_search_to_history(query):
    history = st.session_state.search_history
    normalized_query = query.casefold()
    history = [
        previous_query
        for previous_query in history
        if previous_query.casefold() != normalized_query
    ]
    history.insert(0, query)
    st.session_state.search_history = history[:5]


def results_to_csv(results_by_strategy, gold_pmids):
    output = io.StringIO(newline="")
    fieldnames = [
        "strategy", "rank", "pmid", "title", "score", "gold_match", "abstract"
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for strategy_name, documents in results_by_strategy.items():
        for document in documents:
            pmid = str(document.get("pmid", ""))
            writer.writerow({
                "strategy": strategy_name,
                "rank": document.get("rank", ""),
                "pmid": pmid,
                "title": document.get("title", ""),
                "score": document.get("score", ""),
                "gold_match": bool(pmid and pmid in gold_pmids),
                "abstract": document.get("text", ""),
            })
    return output.getvalue()


def copy_pmid_control(pmid, control_id):
    pmid_json = (
        json.dumps(pmid)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return f"""
        <div>
            <button type="button" class="copy-pmid-button"
                    id="copy-pmid-{control_id}">Copy PMID</button>
            <span class="copy-pmid-status" id="copy-status-{control_id}"
                  aria-live="polite"></span>
        </div>
        <script>
        (() => {{
            const button = document.getElementById("copy-pmid-{control_id}");
            const status = document.getElementById("copy-status-{control_id}");
            const pmid = {pmid_json};
            button.addEventListener("click", async () => {{
                try {{
                    if (!navigator.clipboard || !window.isSecureContext) {{
                        throw new Error("Clipboard API unavailable");
                    }}
                    await navigator.clipboard.writeText(pmid);
                }} catch (error) {{
                    const textarea = document.createElement("textarea");
                    textarea.value = pmid;
                    textarea.style.position = "fixed";
                    textarea.style.opacity = "0";
                    document.body.appendChild(textarea);
                    textarea.select();
                    let copied = false;
                    try {{
                        copied = document.execCommand("copy");
                    }} catch (fallbackError) {{
                        copied = false;
                    }} finally {{
                        textarea.remove();
                    }}
                    if (!copied) {{
                        status.textContent = "Copy unavailable";
                        return;
                    }}
                }}
                status.textContent = "Copied";
            }});
        }})();
        </script>
    """


@st.cache_data
def load_analysis_csv(path):
    report_path = Path(path)
    if not report_path.is_file():
        return None, f"Report not found: {report_path}"
    try:
        return pd.read_csv(report_path), None
    except (
        OSError,
        UnicodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ) as error:
        return None, f"Could not load {report_path.name}: {error}"


def analysis_strategy_label(strategy):
    labels = {
        "bm25": "BM25",
        "minilm": "MiniLM",
        "medcpt": "MedCPT",
        "hybrid": "Hybrid",
        "hybrid_rerank": "Hybrid + Rerank",
    }
    return labels.get(str(strategy), str(strategy))


def render_analysis_dashboard():
    st.markdown(
        '<div class="brand-kicker">MEDICAL LITERATURE WORKSPACE</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<h1 class="page-heading">Analysis &amp; Evaluation</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="page-description">'
        'Experimental results generated from the existing evaluation reports. '
        'Opening this section does not run retrieval experiments.'
        '</p>',
        unsafe_allow_html=True,
    )

    reports = {
        report_name: load_analysis_csv(str(report_path))
        for report_name, report_path in ANALYSIS_REPORTS.items()
    }
    summary, summary_error = reports["Summary metrics"]
    question_results, question_results_error = reports[
        "Question-level retrieval results"
    ]

    st.markdown(
        '<div class="section-heading">Overall experimental summary</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-description">'
        'Counts and averages below are read from the generated reports.'
        '</div>',
        unsafe_allow_html=True,
    )
    strategy_count = None
    question_count = None
    if summary is not None and {"strategy", "n_questions"}.issubset(summary.columns):
        strategy_count = summary["strategy"].nunique()
        question_count = pd.to_numeric(
            summary["n_questions"], errors="coerce"
        ).max()
    elif question_results is not None and {
        "strategy", "qid"
    }.issubset(question_results.columns):
        strategy_count = question_results["strategy"].nunique()
        question_count = question_results["qid"].nunique()

    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "Retrieval strategies",
        str(strategy_count) if strategy_count is not None else "Unavailable",
    )
    metric_columns[1].metric(
        "Evaluation questions",
        (
            f"{int(question_count):,}"
            if pd.notna(question_count)
            else "Unavailable"
        ),
    )
    metric_columns[2].metric(
        "Completed retrieval runs",
        (
            f"{len(question_results):,}"
            if question_results is not None
            else "Unavailable"
        ),
    )
    if summary_error:
        st.info(summary_error)
    if question_results_error:
        st.info(question_results_error)

    st.markdown(
        '<div class="section-heading">Retrieval performance comparison</div>',
        unsafe_allow_html=True,
    )
    if summary is None:
        st.info(summary_error)
    else:
        required_metrics = {
            "strategy", "recall1", "recall5", "mrr", "n_questions"
        }
        missing_metrics = required_metrics - set(summary.columns)
        if missing_metrics:
            st.warning(
                "Summary report is missing required columns: "
                + ", ".join(sorted(missing_metrics))
            )
        else:
            comparison = summary.copy()
            comparison["strategy"] = comparison["strategy"].map(
                analysis_strategy_label
            )
            comparison = comparison.rename(columns={
                "strategy": "Strategy",
                "recall1": "Recall@1",
                "recall5": "Recall@5",
                "mrr": "MRR",
                "n_questions": "Questions",
            })
            metric_format = {
                column: st.column_config.NumberColumn(format="%.4f")
                for column in ("Recall@1", "Recall@5", "MRR")
            }
            if "mean_latency_s" in comparison.columns:
                comparison = comparison.rename(
                    columns={"mean_latency_s": "Mean latency (s)"}
                )
                metric_format["Mean latency (s)"] = (
                    st.column_config.NumberColumn(format="%.4f")
                )
            st.dataframe(
                comparison,
                hide_index=True,
                width="stretch",
                column_config=metric_format,
            )
            st.caption(
                "Recall@1 and Recall@5 are average binary hit rates at those "
                "cutoffs; MRR is mean reciprocal rank across questions."
            )

    st.markdown(
        '<div class="section-heading">Research charts</div>',
        unsafe_allow_html=True,
    )
    for chart_row in range(0, len(ANALYSIS_CHARTS), 2):
        chart_columns = st.columns(2, gap="large")
        for chart_index, chart_column in enumerate(
            chart_columns, start=chart_row
        ):
            title, filename, explanation = ANALYSIS_CHARTS[chart_index]
            chart_path = RESULTS_PATH / "charts" / filename
            with chart_column:
                st.markdown(f"#### {title}")
                if chart_path.is_file():
                    try:
                        st.image(str(chart_path), width="stretch")
                    except (OSError, ValueError) as error:
                        st.warning(f"Could not display {filename}: {error}")
                else:
                    st.info(f"Chart unavailable: {chart_path}")
                st.caption(explanation)

    st.markdown(
        '<div class="section-heading">Latency analysis</div>',
        unsafe_allow_html=True,
    )
    if summary is not None and {
        "strategy", "mean_latency_s"
    }.issubset(summary.columns):
        latency = summary[["strategy", "mean_latency_s"]].copy()
        latency["strategy"] = latency["strategy"].map(analysis_strategy_label)
        latency["mean_latency_s"] = pd.to_numeric(
            latency["mean_latency_s"], errors="coerce"
        )
        latency = latency.dropna(subset=["mean_latency_s"])
        if not latency.empty:
            latency_chart = alt.Chart(latency).encode(
                x=alt.X(
                    "strategy:N",
                    sort=latency["strategy"].tolist(),
                    axis=alt.Axis(title="Retrieval strategy", labelAngle=-20),
                ),
                y=alt.Y(
                    "mean_latency_s:Q",
                    scale=alt.Scale(
                        type="symlog",
                        domainMin=0,
                        constant=0.01,
                    ),
                    axis=alt.Axis(
                        title="Mean retrieval execution time (seconds)"
                    ),
                ),
                tooltip=[
                    alt.Tooltip("strategy:N", title="Retrieval strategy"),
                    alt.Tooltip(
                        "mean_latency_s:Q",
                        title="Mean latency (seconds)",
                        format=".4f",
                    ),
                ],
            )
            st.altair_chart(
                latency_chart.mark_bar().encode(
                    color=alt.Color(
                        "strategy:N",
                        legend=None,
                        scale=alt.Scale(scheme="tableau10"),
                    )
                )
                + latency_chart.mark_text(
                    dy=-8,
                    fontSize=11,
                    color="#192638",
                ).encode(
                    text=alt.Text("mean_latency_s:Q", format=".4f")
                ),
                width="stretch",
            )
            latency_display = latency.rename(columns={
                "strategy": "Strategy",
                "mean_latency_s": "Mean latency (seconds)",
            })
            st.dataframe(
                latency_display,
                hide_index=True,
                width="stretch",
                column_config={
                    "Mean latency (seconds)": st.column_config.NumberColumn(
                        format="%.4f"
                    )
                },
            )
        else:
            st.info("The summary report has no numeric latency values.")
    else:
        st.info(
            "Mean latency is unavailable because the summary report or its "
            "`mean_latency_s` column is missing."
        )
    st.caption(
        "Latency is the measured retrieval execution time, not a measure of "
        "clinical performance."
    )

    st.markdown(
        '<div class="section-heading">Question-type analysis</div>',
        unsafe_allow_html=True,
    )
    question_types, question_types_error = reports["Recall@5 by question type"]
    if question_types is None:
        st.info(question_types_error)
    elif "strategy" not in question_types.columns:
        st.warning("Question-type report is missing its strategy column.")
    else:
        question_type_display = question_types.copy()
        question_type_display["strategy"] = question_type_display[
            "strategy"
        ].map(analysis_strategy_label)
        question_type_display = question_type_display.rename(
            columns={"strategy": "Strategy"}
        )
        category_config = {
            column: st.column_config.NumberColumn(format="%.4f")
            for column in question_type_display.columns
            if column != "Strategy"
        }
        st.dataframe(
            question_type_display,
            hide_index=True,
            width="stretch",
            column_config=category_config,
        )
        if category_config:
            category_columns = list(category_config)
            question_type_chart_data = question_type_display.melt(
                id_vars="Strategy",
                value_vars=category_columns,
                var_name="Question type",
                value_name="Recall@5",
            )
            strategy_order = question_type_display["Strategy"].tolist()
            grouped_recall_chart = alt.Chart(
                question_type_chart_data
            ).mark_bar().encode(
                x=alt.X(
                    "Question type:N",
                    sort=category_columns,
                    axis=alt.Axis(title="Question type"),
                ),
                xOffset=alt.XOffset(
                    "Strategy:N",
                    sort=strategy_order,
                ),
                y=alt.Y(
                    "Recall@5:Q",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(title="Recall@5", format=".0%"),
                ),
                color=alt.Color(
                    "Strategy:N",
                    sort=strategy_order,
                    scale=alt.Scale(scheme="tableau10"),
                    legend=alt.Legend(
                        title="Retrieval strategy",
                        orient="bottom",
                        columns=3,
                    ),
                ),
                tooltip=[
                    alt.Tooltip("Question type:N"),
                    alt.Tooltip("Strategy:N"),
                    alt.Tooltip("Recall@5:Q", format=".4f"),
                ],
            ).properties(height=360)
            st.altair_chart(
                grouped_recall_chart,
                width="stretch",
            )
        st.caption(
            "Category names and Recall@5 values are taken from "
            "`recall5_by_type.csv`."
        )

    st.markdown(
        '<div class="section-heading">Statistical testing</div>',
        unsafe_allow_html=True,
    )
    statistical_tests, statistical_error = reports["Statistical tests"]
    if statistical_tests is None:
        st.info(statistical_error)
    else:
        required_test_columns = {
            "s1", "s2", "wilcoxon_stat", "p_raw", "p_adjusted",
            "significant_at_0.05",
        }
        missing_test_columns = required_test_columns - set(
            statistical_tests.columns
        )
        if missing_test_columns:
            st.warning(
                "Statistical test report is missing columns: "
                + ", ".join(sorted(missing_test_columns))
            )
        else:
            tests_display = statistical_tests.rename(columns={
                "s1": "Strategy 1",
                "s2": "Strategy 2",
                "wilcoxon_stat": "Wilcoxon statistic",
                "p_raw": "Raw p-value",
                "p_adjusted": "Holm-adjusted p-value",
                "significant_at_0.05": "Significant at 0.05 (reported)",
            }).copy()
            tests_display["Strategy 1"] = tests_display[
                "Strategy 1"
            ].map(analysis_strategy_label)
            tests_display["Strategy 2"] = tests_display[
                "Strategy 2"
            ].map(analysis_strategy_label)
            st.markdown(
                "Pairwise Wilcoxon signed-rank tests with Holm–Bonferroni "
                "adjustment (as identified by the analysis script)."
            )
            test_number_columns = (
                "Wilcoxon statistic",
                "Raw p-value",
                "Holm-adjusted p-value",
            )
            st.dataframe(
                tests_display,
                hide_index=True,
                width="stretch",
                column_config={
                    column: st.column_config.NumberColumn(format="%.6f")
                    for column in test_number_columns
                },
            )
            st.caption(
                "The significance flag is displayed as supplied in the CSV. "
                "The omnibus Friedman result is printed by `analyse.py` but "
                "is not persisted in the available reports."
            )

    st.markdown(
        '<div class="section-heading">Error analysis</div>',
        unsafe_allow_html=True,
    )
    error_analysis, error_analysis_error = reports["Error analysis"]
    if error_analysis is None:
        st.info(error_analysis_error)
    elif "category" not in error_analysis.columns:
        st.warning("Error-analysis report is missing its category column.")
    else:
        category_counts = error_analysis["category"].value_counts(
            dropna=False
        )
        category_summary = pd.DataFrame({
            "Error category": category_counts.index,
            "Questions": category_counts.values,
            "Share of questions": category_counts.values
            / max(len(error_analysis), 1),
        })
        st.dataframe(
            category_summary,
            hide_index=True,
            width="stretch",
            column_config={
                "Share of questions": st.column_config.NumberColumn(
                    format="percent"
                )
            },
        )
        failure_columns = [
            strategy
            for _, strategy in STRATEGIES
            if strategy in error_analysis.columns
        ]
        if failure_columns:
            failure_counts = pd.DataFrame({
                "Strategy": [
                    analysis_strategy_label(strategy)
                    for strategy in failure_columns
                ],
                "Failed questions (Recall@5 = 0)": [
                    pd.to_numeric(
                        error_analysis[strategy], errors="coerce"
                    ).eq(0).sum()
                    for strategy in failure_columns
                ],
            })
            st.dataframe(
                failure_counts,
                hide_index=True,
                width="stretch",
            )
        with st.expander("View question-level error analysis"):
            error_details = error_analysis.copy()
            if "strategy" in error_details.columns:
                error_details["strategy"] = error_details[
                    "strategy"
                ].map(analysis_strategy_label)
            st.dataframe(
                error_details,
                hide_index=True,
                width="stretch",
            )
        st.caption(
            "Categories use Recall@5 across strategies: `all_fail` means none "
            "succeed, `partial_fail` a mix, `solo_winner` exactly one succeeds, "
            "and `all_succeed` that all succeed. Outcomes are read directly "
            "from `error_analysis.csv`."
        )

    st.markdown(
        '<div class="section-heading">Download reports</div>',
        unsafe_allow_html=True,
    )
    download_columns = st.columns(3)
    for index, (report_name, report_path) in enumerate(
        ANALYSIS_REPORTS.items()
    ):
        with download_columns[index % len(download_columns)]:
            if not report_path.is_file():
                st.button(
                    report_path.name,
                    disabled=True,
                    width="stretch",
                    key=f"missing_report_{index}",
                )
                st.caption(f"Unavailable: {report_path}")
                continue
            try:
                report_contents = report_path.read_bytes()
            except OSError as error:
                st.warning(f"Could not read {report_path.name}: {error}")
                continue
            st.download_button(
                report_name,
                data=report_contents,
                file_name=report_path.name,
                mime="text/csv",
                key=f"download_analysis_report_{index}",
                width="stretch",
            )

    st.markdown(
        """
        <div class="footer-note">
            MedRAG Research Prototype &nbsp;·&nbsp;
            PubMed abstract corpus &nbsp;·&nbsp;
            Experimental retrieval study
        </div>
        """,
        unsafe_allow_html=True,
    )


if "search_history" not in st.session_state:
    st.session_state.search_history = []
if "max_results" not in st.session_state:
    st.session_state.max_results = 5
if "evaluation_mode" not in st.session_state:
    st.session_state.evaluation_mode = False
if "evaluation_question_id" not in st.session_state:
    st.session_state.evaluation_question_id = ""

evaluation_questions, evaluation_error = load_evaluation_questions()
st.session_state.evaluation_questions = evaluation_questions
if (
    evaluation_questions
    and st.session_state.evaluation_question_id
    not in {entry["qid"] for entry in evaluation_questions}
):
    st.session_state.evaluation_question_id = evaluation_questions[0]["qid"]

availability = detect_strategy_availability()


# --------------------------------------------------
# Professional UI styling
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --navy: #142238;
    --navy-light: #1D304B;
    --teal: #147D75;
    --teal-hover: #10675F;
    --page: #F5F7FA;
    --surface: #FFFFFF;
    --border: #E3E8EF;
    --text: #192638;
    --muted: #697789;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--page);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    right: 1.5rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: var(--navy);
    border-right: 1px solid #263A54;
    box-sizing: border-box;
    width: 20rem !important;
    min-width: 20rem !important;
    max-width: 20rem !important;
}

[data-testid="stSidebar"] > div:first-child {
    box-sizing: border-box;
    height: 100vh;
    overflow-x: hidden;
    overflow-y: auto;
    padding: 1.15rem 1rem 1.5rem;
}

[data-testid="stSidebar"] * {
    color: #E8EEF6;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #AEBBCB;
}

[data-testid="stSidebar"] hr {
    border-color: #314159;
}

[data-testid="stSidebar"] label {
    color: #B8C6D8 !important;
    font-weight: 500;
}

/* Sidebar controls */

.retrieval-method {
    display: flex;
    min-height: 43px;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: #20334D !important;
    border: 1px solid #42546C !important;
    border-radius: 8px !important;
    padding: 0 11px;
}

.retrieval-method-name {
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 600;
}

.retrieval-method-status {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: #B8C6D8;
    font-size: 11px;
    font-weight: 500;
}

.retrieval-method-status::before {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #147D75;
    content: "";
}

.recent-search-item {
    display: flex;
    min-height: 37px;
    align-items: center;
    min-width: 0;
    overflow-wrap: anywhere;
    word-break: normal;
    background: #20334D;
    border: 1px solid #42546C;
    border-radius: 8px;
    padding: 7px 9px;
    color: #FFFFFF;
    font-size: 11px;
    line-height: 1.4;
}

.recent-search-empty {
    color: #B8C6D8;
    font-size: 12px;
    line-height: 1.6;
    padding: 2px 0 5px;
}

[data-testid="stSidebar"] [class*="st-key-history_run_"] button,
[data-testid="stSidebar"] [class*="st-key-history_delete_"] button {
    min-height: 37px;
    padding: 0;
    background: #20334D !important;
    color: #FFFFFF !important;
    border: 1px solid #42546C !important;
    border-radius: 8px !important;
    font-size: 13px;
    opacity: 1 !important;
}

[data-testid="stSidebar"] [class*="st-key-history_run_"] button:hover:not(:disabled),
[data-testid="stSidebar"] [class*="st-key-history_delete_"] button:hover:not(:disabled),
[data-testid="stSidebar"] .st-key-clear_search_history button:hover:not(:disabled) {
    background: #2B4260 !important;
    border-color: #147D75 !important;
}

[data-testid="stSidebar"] [class*="st-key-history_run_"] button:disabled,
[data-testid="stSidebar"] [class*="st-key-history_delete_"] button:disabled {
    background: #20334D !important;
    color: #B8C6D8 !important;
    border-color: #42546C !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] .st-key-clear_search_history button {
    min-height: 36px;
    background: #20334D !important;
    color: #FFFFFF !important;
    border: 1px solid #42546C !important;
    border-radius: 8px !important;
    font-size: 12px;
}

/* Main workspace */

.block-container {
    max-width: 1320px;
    padding-top: 2.6rem;
    padding-bottom: 4rem;
}

.brand-kicker {
    color: var(--teal);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.page-heading {
    color: var(--text);
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.9px;
    line-height: 1.25;
    margin: 0;
}

.page-description {
    color: var(--muted);
    font-size: 14px;
    margin-top: 9px;
    margin-bottom: 27px;
    line-height: 1.7;
}

.section-heading {
    color: var(--text);
    font-size: 18px;
    font-weight: 650;
    margin-bottom: 5px;
}

.section-description {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 14px;
}

[data-testid="stTextInput"] label {
    color: #344256;
    font-size: 13px;
    font-weight: 600;
}

[data-testid="stTextInput"] input {
    background: #FFFFFF !important;
    color: var(--text) !important;
    border: 1px solid #D5DDE7 !important;
    border-radius: 7px !important;
    min-height: 45px;
    font-size: 14px;
}

[data-testid="stTextInput"] input::placeholder {
    color: #8995A5 !important;
    opacity: 1;
}

[data-testid="stTextInput"] input:focus {
    border-color: var(--teal) !important;
    box-shadow: 0 0 0 1px var(--teal) !important;
}

/* Buttons */

.stFormSubmitButton > button {
    background: var(--teal) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--teal) !important;
    border-radius: 7px !important;
    min-height: 43px;
    font-size: 13px;
    font-weight: 600;
    transition: background 0.15s ease;
}

.stFormSubmitButton > button:hover {
    background: var(--teal-hover) !important;
    border-color: var(--teal-hover) !important;
}

[data-testid="stSidebar"] .st-key-max_results_minus button,
[data-testid="stSidebar"] .st-key-max_results_plus button {
    background: #20334D !important;
    color: #FFFFFF !important;
    border: 1px solid #42546C !important;
    border-radius: 8px !important;
    min-height: 43px;
    padding: 0;
    font-size: 22px;
    transition: background 0.15s ease;
}

[data-testid="stSidebar"] .st-key-max_results_minus button:hover:not(:disabled),
[data-testid="stSidebar"] .st-key-max_results_plus button:hover:not(:disabled) {
    background: #2B4260 !important;
    border-color: #42546C !important;
}

[data-testid="stSidebar"] .st-key-max_results_minus button:disabled,
[data-testid="stSidebar"] .st-key-max_results_plus button:disabled {
    background: #20334D !important;
    color: #B8C6D8 !important;
    border-color: #42546C !important;
    opacity: 1 !important;
}

.max-results-label {
    padding-top: 0.6rem;
    margin-bottom: 0.35rem;
    color: #D9E2ED !important;
    font-size: 13px;
    font-weight: 500;
}

.max-results-display {
    display: flex;
    min-height: 43px;
    align-items: center;
    justify-content: center;
    border: 1px solid #42546C;
    border-radius: 8px;
    background: #20334D;
    color: #FFFFFF !important;
    font-size: 22px;
    font-weight: 700;
    line-height: 1;
}

/* Result cards */

[class*="st-key-result_card_"] [data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 9px !important;
    padding: 12px 13px !important;
}

[class*="st-key-result_card_"] [data-testid="stVerticalBlock"] {
    gap: 0.35rem;
}

[class*="st-key-result_card_"] [data-testid="stMarkdownContainer"] p {
    margin-bottom: 0;
}

.result-topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 4px;
}

.result-rank {
    color: var(--teal);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}

.result-pmid {
    color: #738196;
    font-size: 12px;
    font-weight: 500;
}

.result-title {
    color: var(--text);
    font-size: 15px;
    font-weight: 650;
    line-height: 1.4;
    margin: 0 0 5px;
    overflow-wrap: anywhere;
    word-break: normal;
    hyphens: auto;
}

.abstract-preview {
    color: #526174;
    font-size: 12px;
    line-height: 1.55;
    overflow-wrap: anywhere;
    margin: 2px 0;
}

.abstract-dialog-text {
    max-height: 62vh;
    overflow-y: auto;
    overflow-x: hidden;
    padding: 14px 16px;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    font-size: 15px;
    line-height: 1.75;
    overflow-wrap: anywhere;
    white-space: normal;
}

[data-testid="stModal"] > div {
    width: 90vw !important;
    max-width: 90vw !important;
}

[data-testid="stDialog"] {
    width: 90vw !important;
    max-width: 1200px !important;
}

[data-testid="stModal"] [data-testid="stDialog"] {
    max-height: calc(100vh - 5rem);
    overflow-y: auto;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 5px;
    flex-wrap: wrap;
}

.stTabs [data-baseweb="tab"] {
    min-height: 42px;
    padding: 0 13px;
    color: #425166;
    font-size: 13px;
}

.stTabs [aria-selected="true"] {
    color: var(--teal) !important;
}

.evaluation-verdict-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0;
    margin: 0.8rem 0 1rem;
    padding: 0.35rem 0.55rem;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 7px;
    color: var(--text);
    font-size: 12px;
    line-height: 1.5;
}

.evaluation-verdict-heading,
.evaluation-verdict-item {
    padding: 0.2rem 0.55rem;
    white-space: nowrap;
}

.evaluation-verdict-heading {
    color: var(--muted);
    font-weight: 600;
}

.evaluation-verdict-item {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    border-left: 1px solid var(--border);
}

.evaluation-verdict-name {
    font-weight: 500;
}

.evaluation-verdict-icon,
.evaluation-verdict-status {
    font-weight: 600;
}

.evaluation-verdict-icon {
    font-size: 14px;
}

.evaluation-verdict-status {
    font-size: 11px;
}

.evaluation-verdict-icon.correct,
.evaluation-verdict-status.correct {
    color: #147D52;
}

.evaluation-verdict-icon.incorrect,
.evaluation-verdict-status.incorrect {
    color: #B42318;
}

.evaluation-verdict-icon.neutral,
.evaluation-verdict-status.neutral {
    color: #7A8797;
}

.result-metadata {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
    color: #697789;
    font-size: 11px;
    line-height: 1.4;
}

.result-score {
    display: inline-block;
    background: #EDF6F4;
    color: #11675F;
    border-radius: 5px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
}

[class*="st-key-result_card_"] [data-testid="stExpander"] {
    margin: 0;
}

[class*="st-key-pubmed_link_"] a {
    background: #147D75 !important;
    color: #FFFFFF !important;
    border: 1px solid #147D75 !important;
    border-radius: 7px !important;
    min-height: 38px;
    font-size: 12px;
    font-weight: 600;
}

[class*="st-key-pubmed_link_"] a:hover {
    background: #10675F !important;
    border-color: #10675F !important;
}

.copy-pmid-button {
    min-height: 38px;
    padding: 0 11px;
    background: #20334D;
    color: #FFFFFF;
    border: 1px solid #42546C;
    border-radius: 7px;
    font: 600 12px 'Inter', sans-serif;
    cursor: pointer;
    white-space: nowrap;
}

.copy-pmid-button:hover {
    background: #2B4260;
    border-color: #147D75;
}

.copy-pmid-status {
    margin-left: 7px;
    color: #147D75;
    font: 11px 'Inter', sans-serif;
}

/* Expanders */

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 14px;
}

[data-testid="stExpander"] summary {
    color: #344256;
    font-size: 13px;
    font-weight: 500;
}

/* Other */

div[data-testid="stCaptionContainer"] p {
    color: var(--muted);
    font-size: 12px;
}

[data-testid="stAlert"] {
    border-radius: 8px;
}

.footer-note {
    color: #8792A1;
    font-size: 11px;
    border-top: 1px solid var(--border);
    padding-top: 17px;
    margin-top: 35px;
}

@media (max-width: 768px) {
    .block-container {
        padding: 1.3rem 1rem 3rem 1rem;
    }

    .page-heading {
        font-size: 24px;
    }

}

@media (max-width: 520px) {
    [data-testid="stSidebar"] {
        width: 88vw !important;
        min-width: 0 !important;
        max-width: 88vw !important;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-right: 0.85rem;
        padding-left: 0.85rem;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    st.markdown("""
    <div style="padding: 5px 0 18px 0;">
        <div style="font-size:25px;font-weight:700;letter-spacing:-1px;">
            Med<span style="color:#55B9AD;">RAG</span>
        </div>
        <div style="font-size:11px;color:#AEBBCB;margin-top:5px;
                    letter-spacing:1.1px;text-transform:uppercase;">
            Medical Literature Research
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Workspace")
    app_section = st.radio(
        "Workspace section",
        ("Research Search", "Analysis & Evaluation"),
        key="app_section",
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### Search configuration")

    st.markdown(
        '<div class="max-results-label">Retrieval strategies</div>',
        unsafe_allow_html=True,
    )
    for strategy_name, _ in STRATEGIES:
        strategy_status = availability[strategy_name]
        status_text = strategy_availability_label(
            strategy_name, availability
        )
        status_color = (
            "#54C5A6" if status_text == "Available" else "#D5A34B"
        )
        st.markdown(
            '<div class="retrieval-method" style="margin-bottom:6px;">'
            f'<span class="retrieval-method-name">'
            f'{html.escape(strategy_name)}</span>'
            f'<span class="retrieval-method-status" '
            f'style="color:{status_color};">{status_text}</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        if not strategy_status["available"]:
            st.caption(strategy_status["reason"])

    st.markdown(
        '<div class="max-results-label">Maximum results</div>',
        unsafe_allow_html=True,
    )

    minus_column, count_column, plus_column = st.columns(
        [1, 1.25, 1],
        gap="small",
    )

    with minus_column:
        st.button(
            "−",
            key="max_results_minus",
            help="Decrease maximum results",
            disabled=st.session_state.max_results <= 1,
            use_container_width=True,
            on_click=decrease_max_results,
        )

    with count_column:
        count_display = st.empty()

    with plus_column:
        st.button(
            "+",
            key="max_results_plus",
            help="Increase maximum results",
            disabled=st.session_state.max_results >= 10,
            use_container_width=True,
            on_click=increase_max_results,
        )

    count_display.markdown(
        f'<div class="max-results-display">'
        f'{st.session_state.max_results}</div>',
        unsafe_allow_html=True,
    )

    top_k = st.session_state.max_results

    st.divider()

    history_container = st.container()

    st.divider()

    st.markdown("### System status")

    for strategy_name, _ in STRATEGIES:
        status = availability[strategy_name]
        status_text = strategy_availability_label(
            strategy_name, availability
        ).casefold()
        status_color = "#54C5A6" if status["available"] else "#D5A34B"
        st.markdown(
            f'<div style="font-size:12px;line-height:2;">'
            f'<span style="color:{status_color};">●</span> '
            f'&nbsp; {html.escape(strategy_name)} {status_text}</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    st.markdown("""
    <div style="font-size:11px;color:#AEBBCB;line-height:1.7;">
        Experimental research interface<br>
        Corpus: PubMed abstracts<br><br>
        Not intended for clinical diagnosis
        or treatment decisions.
    </div>
    """, unsafe_allow_html=True)


if app_section == "Analysis & Evaluation":
    render_analysis_dashboard()
    st.stop()


# --------------------------------------------------
# Main header
# --------------------------------------------------

st.markdown(
    '<div class="brand-kicker">MEDICAL LITERATURE WORKSPACE</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<h1 class="page-heading">Medical Research Search</h1>',
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="page-description">'
    'Explore relevant publications from the curated PubMed abstract corpus. '
    'Search, inspect and review retrieved evidence.'
    '</p>',
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Search form
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">Optional evaluation</div>',
    unsafe_allow_html=True,
)
if evaluation_error:
    st.warning(evaluation_error)
elif not evaluation_questions:
    st.info("The evaluation dataset contains no valid questions.")

st.checkbox(
    "Evaluation mode",
    key="evaluation_mode",
    disabled=not evaluation_questions,
    on_change=populate_evaluation_query,
    help="Select a dataset question and optionally compare its Gold PMID(s).",
)
if st.session_state.evaluation_mode and evaluation_questions:
    question_by_id = {
        entry["qid"]: entry for entry in evaluation_questions
    }
    st.selectbox(
        "Evaluation question",
        options=list(question_by_id),
        format_func=lambda qid: (
            f'{qid}: {question_by_id[qid]["question"]}'
        ),
        key="evaluation_question_id",
        on_change=populate_evaluation_query,
    )

selected_evaluation = next(
    (
        entry for entry in evaluation_questions
        if entry["qid"] == st.session_state.get("evaluation_question_id")
    ),
    None,
)

with st.form("research_search", border=False):
    query = st.text_input(
        "Research question",
        placeholder="e.g. What are the treatment approaches for type 2 diabetes?",
        key="research_query",
    )

    submitted = st.form_submit_button(
        "Search literature",
        use_container_width=True,
    )

# --------------------------------------------------
# Search and results
# --------------------------------------------------

if "last_search_query" not in st.session_state:
    st.session_state.last_search_query = ""
if "last_search_results" not in st.session_state:
    st.session_state.last_search_results = {}
if "last_search_errors" not in st.session_state:
    st.session_state.last_search_errors = {}
if "last_search_top_k" not in st.session_state:
    st.session_state.last_search_top_k = 0
if "last_search_gold_pmids" not in st.session_state:
    st.session_state.last_search_gold_pmids = []
if "last_search_eval_qid" not in st.session_state:
    st.session_state.last_search_eval_qid = ""

pending_history_search = st.session_state.pop("pending_history_search", None)
search_requested = submitted or pending_history_search is not None

if search_requested:
    search_query = (
        query.strip()
        if submitted
        else pending_history_search.strip()
    )
    if not search_query:
        st.warning("Enter a research question to begin searching.")

    else:
        add_search_to_history(search_query)
        retriever_loaders = {
            "BM25": load_bm25_retriever,
            "MiniLM": load_minilm_retriever,
            "MedCPT": load_medcpt_retriever,
            "Hybrid": load_hybrid_retriever,
            "Hybrid + Rerank": load_reranked_retriever,
        }
        results_by_strategy = {}
        errors_by_strategy = {}

        gold_pmids = []
        eval_qid = ""
        if (
            st.session_state.evaluation_mode
            and selected_evaluation
            and selected_evaluation["question"] == search_query
        ):
            gold_pmids = selected_evaluation["gold_pmids"]
            eval_qid = selected_evaluation["qid"]

        for strategy_name, _ in STRATEGIES:
            strategy_status = availability[strategy_name]
            if strategy_name == "Hybrid + Rerank":
                can_attempt_reranker = (
                    availability["Hybrid"]["available"]
                    and not st.session_state.get(
                        "reranker_initialization_error"
                    )
                )
                if not can_attempt_reranker:
                    continue
            elif not strategy_status["available"]:
                continue

            try:
                with st.spinner(
                    f"Initializing and searching {strategy_name}..."
                ):
                    retriever = retriever_loaders[strategy_name]()
                    strategy_results = retriever.retrieve(search_query, top_k)
                results_by_strategy[strategy_name] = strategy_results
                if strategy_name == "Hybrid + Rerank":
                    st.session_state.reranker_initialized = True
                    st.session_state.pop(
                        "reranker_initialization_error", None
                    )
                    availability[strategy_name]["available"] = True
            except Exception as error:
                errors_by_strategy[strategy_name] = str(error)
                if strategy_name == "Hybrid + Rerank":
                    st.session_state.reranker_initialized = False
                    st.session_state.reranker_initialization_error = str(
                        error
                    )
                    availability[strategy_name]["available"] = False

        st.session_state.last_search_query = search_query
        st.session_state.last_search_results = results_by_strategy
        st.session_state.last_search_errors = errors_by_strategy
        st.session_state.last_search_top_k = top_k
        st.session_state.last_search_gold_pmids = gold_pmids
        st.session_state.last_search_eval_qid = eval_qid
        st.session_state.reveal_gold_pmids = False

if st.session_state.evaluation_mode and selected_evaluation:
    current_verdicts = evaluation_verdicts(
        st.session_state.last_search_results,
        st.session_state.last_search_errors,
        availability,
        selected_evaluation,
        st.session_state.last_search_query,
        st.session_state.last_search_eval_qid,
        st.session_state.last_search_top_k,
        top_k,
    )
    render_evaluation_verdict_strip(current_verdicts, top_k)

with history_container:
    st.markdown("### Recent searches")
    recent_searches = st.session_state.search_history
    if recent_searches:
        for recent_query in recent_searches:
            query_key = hashlib.sha256(
                recent_query.encode("utf-8")
            ).hexdigest()
            query_column, run_column, delete_column = st.columns(
                [5, 1, 1],
                gap="small",
                vertical_alignment="center",
            )
            with query_column:
                st.markdown(
                    '<div class="recent-search-item">'
                    f'{html.escape(recent_query)}'
                    '</div>',
                    unsafe_allow_html=True,
                )
            with run_column:
                st.button(
                    "▶",
                    key=f"history_run_{query_key}",
                    help="Run this search",
                    use_container_width=True,
                    on_click=run_history_query,
                    args=(recent_query,),
                )
            with delete_column:
                st.button(
                    "×",
                    key=f"history_delete_{query_key}",
                    help="Delete this search",
                    use_container_width=True,
                    on_click=delete_history_query,
                    args=(recent_query,),
                )
    else:
        st.markdown(
            '<div class="recent-search-empty">'
            'No recent searches yet. Your searches will appear here.'
            '</div>',
            unsafe_allow_html=True,
        )

    st.button(
        "Clear history",
        key="clear_search_history",
        use_container_width=True,
        disabled=not recent_searches,
        on_click=clear_search_history,
    )

if st.session_state.last_search_query:
    st.markdown(
        '<div class="section-heading">Retrieval comparison</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-description">'
        'Each available strategy uses the same query and requested result count.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.text(f"Search: {st.session_state.last_search_query}")
    results_by_strategy = st.session_state.last_search_results
    errors_by_strategy = st.session_state.last_search_errors
    gold_pmids = set(st.session_state.last_search_gold_pmids)

    if st.session_state.last_search_eval_qid:
        st.caption(
            f'Evaluation question: {st.session_state.last_search_eval_qid}. '
            "Retrieved documents matching Gold PMIDs are labeled."
        )
        st.checkbox(
            "Reveal Gold PMID(s)",
            key="reveal_gold_pmids",
        )
        if st.session_state.reveal_gold_pmids:
            st.info("Gold PMID(s): " + ", ".join(sorted(gold_pmids)))

    action_column, clear_column, _ = st.columns([1, 1, 5], gap="small")
    with action_column:
        st.download_button(
            "Export CSV",
            data=results_to_csv(results_by_strategy, gold_pmids),
            file_name="medrag_search_results.csv",
            mime="text/csv",
            key="export_search_results",
            disabled=not any(results_by_strategy.values()),
            use_container_width=True,
        )
    with clear_column:
        st.button(
            "Clear results",
            key="clear_search_results",
            on_click=clear_search_results,
            use_container_width=True,
        )

    if not results_by_strategy and not errors_by_strategy:
        st.info("No retrieval strategies are currently available.")

    strategy_tabs = st.tabs([strategy_name for strategy_name, _ in STRATEGIES])
    for (strategy_name, _), strategy_tab in zip(STRATEGIES, strategy_tabs):
        with strategy_tab:
            status_label = strategy_availability_label(
                strategy_name, availability
            )
            st.markdown(f"#### {status_label}")

            if strategy_name in errors_by_strategy:
                st.error(
                    f"Search failed for {strategy_name}: "
                    f"{errors_by_strategy[strategy_name]}"
                )
                continue

            strategy_status = availability[strategy_name]
            if (
                strategy_name == "Hybrid + Rerank"
                and strategy_name not in results_by_strategy
                and not strategy_status["available"]
            ):
                st.info(strategy_status["reason"])
                continue
            if (
                not strategy_status["available"]
                and strategy_name not in results_by_strategy
            ):
                st.info(strategy_status["reason"])
                continue

            documents = results_by_strategy.get(strategy_name, [])
            if not documents:
                st.info("No publications were returned.")
                continue

            for row_start in range(0, len(documents), 2):
                result_columns = st.columns(2, gap="medium")
                for column_index, result_index in enumerate(
                    range(row_start, min(row_start + 2, len(documents)))
                ):
                    document = documents[result_index]
                    title_value = str(
                        document.get("title") or "Untitled publication"
                    )
                    pmid_value = str(document.get("pmid") or "")
                    pmid_display = pmid_value or "Unavailable"
                    rank_value = str(document.get("rank", "-"))
                    try:
                        score = float(document.get("score", 0.0))
                        score_display = f"{score:.4f}"
                    except (TypeError, ValueError):
                        score_display = "Unavailable"
                    abstract = str(document.get("text") or "")
                    preview = abstract[:240].strip()
                    if len(abstract) > 240:
                        preview += "..."
                    is_gold_match = bool(
                        pmid_value and pmid_value in gold_pmids
                    )
                    result_key = hashlib.sha256(
                        f"{strategy_name}:{result_index}:{pmid_value}".encode(
                            "utf-8"
                        )
                    ).hexdigest()

                    with result_columns[column_index]:
                        with st.container(
                            key=f"result_card_{result_key}",
                            border=True,
                        ):
                            st.markdown(
                                f"""
                                <div class="result-topline">
                                    <span class="result-rank">
                                        RESULT {html.escape(rank_value)}
                                    </span>
                                </div>
                                <div class="result-title">
                                    {html.escape(title_value)}
                                </div>
                                <div class="result-metadata">
                                    <span class="result-pmid">
                                        PMID: {html.escape(pmid_display)}
                                    </span>
                                    <span class="result-score">
                                        Score: {score_display}
                                    </span>
                                </div>
                                <div class="abstract-preview">
                                    {html.escape(preview or "No abstract available.")}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            if is_gold_match:
                                st.success("Gold PMID match")

                            if pmid_value:
                                pubmed_column, copy_column = st.columns(
                                    2, gap="small"
                                )
                                with pubmed_column:
                                    st.link_button(
                                        "Open in PubMed",
                                        f"https://pubmed.ncbi.nlm.nih.gov/"
                                        f"{quote(pmid_value, safe='')}/",
                                        key=f"pubmed_link_{result_key}",
                                        type="secondary",
                                        use_container_width=True,
                                    )
                                with copy_column:
                                    st.html(
                                        copy_pmid_control(
                                            pmid_value, result_key
                                        ),
                                        unsafe_allow_javascript=True,
                                    )
                            else:
                                st.caption("PMID unavailable")

                            st.button(
                                "Read full abstract",
                                key=f"read_abstract_{result_key}",
                                on_click=open_abstract_dialog,
                                args=(title_value, pmid_value, abstract),
                                use_container_width=True,
                                disabled=not abstract,
                            )

    st.caption(
        "Scores are strategy-specific ranking values. They are not clinical "
        "confidence, evidence grades, or measures of correctness."
    )
else:
    st.markdown(
        '<div class="section-heading">No current results</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-description">'
        'Search the corpus to retrieve publications. Clearing results does '
        'not remove your recent search history.'
        '</div>',
        unsafe_allow_html=True,
    )

if st.session_state.get("active_abstract"):
    render_abstract_dialog()


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown(
    """
    <div class="footer-note">
        MedRAG Research Prototype &nbsp;·&nbsp;
        PubMed abstract corpus &nbsp;·&nbsp;
        Experimental retrieval study
    </div>
    """,
    unsafe_allow_html=True,
)
