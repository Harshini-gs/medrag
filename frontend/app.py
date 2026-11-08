
import csv
import hashlib
import html
import io
import json
import sys
from pathlib import Path
from urllib.parse import quote

import streamlit as st

# --------------------------------------------------
# Paths and retrieval
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "corpus.json"
RETRIEVAL_PATH = ROOT_DIR / "retrieval"

sys.path.insert(0, str(RETRIEVAL_PATH))

from retrievers import BM25Retriever


st.set_page_config(
    page_title="MedRAG | Literature Search",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_retriever():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Corpus not found: {DATA_PATH}")

    return BM25Retriever(corpus_path=str(DATA_PATH))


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
    st.session_state.last_search_results = []
    st.session_state.last_search_top_k = 0
    st.session_state.last_search_strategy = "BM25"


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


def results_to_csv(results):
    output = io.StringIO(newline="")
    fieldnames = ["rank", "pmid", "title", "score", "abstract"]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for document in results:
        writer.writerow({
            "rank": document.get("rank", ""),
            "pmid": document.get("pmid", ""),
            "title": document.get("title", ""),
            "score": document.get("score", ""),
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


if "search_history" not in st.session_state:
    st.session_state.search_history = []
if "max_results" not in st.session_state:
    st.session_state.max_results = 5
strategy = "BM25"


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
    padding: 13px 15px 11px !important;
}

[class*="st-key-result_card_"] [data-testid="stVerticalBlock"] {
    gap: 0.45rem;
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
    font-size: 16px;
    font-weight: 650;
    line-height: 1.45;
    margin: 0 0 7px;
    overflow-wrap: anywhere;
    word-break: normal;
    hyphens: auto;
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

    st.markdown("### Search configuration")

    st.markdown(
        '<div class="max-results-label">Retrieval method</div>'
        '<div class="retrieval-method">'
        '<span class="retrieval-method-name">BM25</span>'
        '<span class="retrieval-method-status">Available</span>'
        '</div>',
        unsafe_allow_html=True,
    )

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

    st.markdown("""
    <div style="font-size:13px;line-height:2.3;">
        <div><span style="color:#54C5A6;">●</span>
        &nbsp; BM25 retrieval available</div>
        <div><span style="color:#D5A34B;">●</span>
        &nbsp; MiniLM index pending</div>
        <div><span style="color:#D5A34B;">●</span>
        &nbsp; MedCPT index pending</div>
        <div><span style="color:#D5A34B;">●</span>
        &nbsp; Hybrid retrieval pending</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    <div style="font-size:11px;color:#AEBBCB;line-height:1.7;">
        Experimental research interface<br>
        Corpus: PubMed abstracts<br><br>
        Not intended for clinical diagnosis
        or treatment decisions.
    </div>
    """, unsafe_allow_html=True)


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
    st.session_state.last_search_results = []
if "last_search_top_k" not in st.session_state:
    st.session_state.last_search_top_k = 0
if "last_search_strategy" not in st.session_state:
    st.session_state.last_search_strategy = "BM25"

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
        try:
            with st.spinner("Searching the PubMed abstract corpus..."):
                retriever = load_retriever()
                results = retriever.retrieve(search_query, top_k)

            st.session_state.last_search_query = search_query
            st.session_state.last_search_results = results
            st.session_state.last_search_top_k = top_k
            st.session_state.last_search_strategy = strategy

        except Exception as error:
            st.error(
                "Search failed. Please check the corpus and retrieval setup."
            )
            st.exception(error)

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
        '<div class="section-heading">Retrieved publications</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-description">'
        'Ranked results from the selected retrieval method.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.text(f"Search: {st.session_state.last_search_query}")
    results = st.session_state.last_search_results
    action_column, clear_column, _ = st.columns([1, 1, 5], gap="small")
    with action_column:
        st.download_button(
            "Export CSV",
            data=results_to_csv(results),
            file_name="medrag_search_results.csv",
            mime="text/csv",
            key="export_search_results",
            disabled=not results,
            use_container_width=True,
        )
    with clear_column:
        st.button(
            "Clear results",
            key="clear_search_results",
            on_click=clear_search_results,
            use_container_width=True,
        )

    if results:
        st.caption(
            f"{len(results)} results returned  |  "
            f"Method: {st.session_state.last_search_strategy}  |  "
            f"Maximum results: {st.session_state.last_search_top_k}"
        )

        for result_index, document in enumerate(results):
            title_value = str(
                document.get("title") or "Untitled publication"
            )
            pmid_value = str(document.get("pmid") or "")
            pmid_display = pmid_value or "Unavailable"
            rank_value = str(document.get("rank", "-"))
            score = float(document.get("score", 0.0))
            abstract = str(document.get("text") or "")
            result_key = hashlib.sha256(
                f"{result_index}:{pmid_value}".encode("utf-8")
            ).hexdigest()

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
                            BM25 score: {score:.4f}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                copy_column, pubmed_column, _ = st.columns(
                    [1.4, 1.8, 5],
                    gap="small",
                )
                with copy_column:
                    if pmid_value:
                        st.html(
                            copy_pmid_control(pmid_value, result_key),
                            unsafe_allow_javascript=True,
                        )
                    else:
                        st.caption("PMID unavailable")
                with pubmed_column:
                    if pmid_value:
                        st.link_button(
                            "Open in PubMed",
                            f"https://pubmed.ncbi.nlm.nih.gov/"
                            f"{quote(pmid_value, safe='')}/",
                            key=f"pubmed_link_{result_key}",
                            type="secondary",
                            use_container_width=True,
                        )

                with st.expander(
                    "Full abstract",
                    key=f"abstract_{result_key}",
                ):
                    st.text(abstract or "No abstract available.")

        st.caption(
            "BM25 scores are retrieval scores used to rank text matches. "
            "They are not clinical confidence, evidence grades, "
            "or measures of correctness."
        )
    else:
        st.info("No publications were returned for this search.")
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
