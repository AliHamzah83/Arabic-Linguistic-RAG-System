"""Streamlit client for Arabic letter-conditioned linguistic RAG."""

from __future__ import annotations

import html
import os
from typing import Any

import httpx
import streamlit as st
from dotenv import load_dotenv


load_dotenv()
DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
ANSWER_TIMEOUT_SECONDS = float(os.getenv("ANSWER_TIMEOUT", "300"))
ANSWER_TIMEOUT = httpx.Timeout(ANSWER_TIMEOUT_SECONDS, connect=15.0)

st.set_page_config(
    page_title="Arabic Linguistic Research",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');

    :root {
        --ink: #102a2a;
        --muted: #647777;
        --paper: #F8FAFC;
        --teal: #0F766E;
        --teal-dark: #115E59;
        --accent: #14B8A6;
        --success: #10B981;
        --line: #e2e9e9;
        --card: #FFFFFF;
    }

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans Arabic', 'DM Sans', sans-serif;
        color: var(--ink);
    }
    .stApp {
        background: var(--paper);
        direction: ltr;
    }
    [data-testid="stSidebar"] {
        direction: rtl;
    }
    .main .block-container {
        direction: rtl;
    }
    [data-testid="stHeader"] { background: rgba(248, 250, 252, .92); }
    [data-testid="stSidebar"] {
        background: #f1f6f5;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .8rem; }
    .block-container { max-width: 1440px; padding-top: 1.8rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: var(--ink); letter-spacing: 0; }
    h1 { font-size: 2.15rem !important; line-height: 1.3 !important; }
    h2 { font-size: 1.35rem !important; }
    h3 { font-size: 1.08rem !important; }
    p, label, .stCaption { color: var(--muted); }
    .brand-lockup {
        padding: .6rem .25rem 1rem;
        border-bottom: 1px solid #dce7e5;
        margin-bottom: .35rem;
    }
    .brand-mark {
        color: var(--teal);
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1;
    }
    .brand-kicker {
        color: var(--muted);
        font-size: .76rem;
        margin-top: .5rem;
    }
    .welcome-panel {
        position: relative;
        overflow: hidden;
        border: 1px solid #dcebe8;
        border-radius: 22px;
        background: linear-gradient(115deg, #ffffff 12%, #f0f8f6 100%);
        padding: 1.7rem 2rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 12px 32px rgba(20, 54, 51, .055);
    }
    .welcome-panel::after {
        content: '';
        position: absolute;
        left: -2.5rem;
        bottom: -5rem;
        width: 13rem;
        height: 13rem;
        border-radius: 50%;
        border: 1px solid rgba(20, 184, 166, .13);
        box-shadow: 0 0 0 1.5rem rgba(20, 184, 166, .035), 0 0 0 3rem rgba(20, 184, 166, .025);
        pointer-events: none;
    }
    .welcome-kicker {
        color: var(--teal);
        font-size: .78rem;
        font-weight: 700;
        margin-bottom: .35rem;
    }
    .welcome-subtitle { color: var(--muted); margin: .15rem 0 0; font-size: .95rem; }
    .welcome-tagline { color: #365b57; margin: .8rem 0 0; font-size: .95rem; }
    .section-heading {
        display: flex;
        align-items: center;
        gap: .55rem;
        margin: 1.25rem 0 .7rem;
        color: #244440;
        font-size: 1rem;
        font-weight: 700;
    }
    .empty-state {
        text-align: center;
        border: 1px dashed #cbdcd8;
        border-radius: 20px;
        background: rgba(255, 255, 255, .72);
        padding: 2rem 1.5rem;
        margin: .7rem 0 1rem;
    }
    .empty-state-icon { font-size: 2.1rem; line-height: 1.2; margin-bottom: .55rem; }
    .empty-state-title { color: var(--teal-dark); font-size: 1.08rem; font-weight: 700; }
    .empty-state-copy { max-width: 35rem; margin: .45rem auto 0; color: var(--muted); line-height: 1.9; }
    .assistant-empty {
        margin: 1.2rem auto;
        color: var(--muted);
        text-align: center;
        font-size: .95rem;
    }
    .assistant-empty span { color: var(--teal); margin-inline-end: .35rem; }
    div.stButton > button[kind="primary"] {
        background: var(--teal);
        border: 1px solid var(--teal);
        color: white;
        border-radius: 13px;
        font-weight: 600;
        min-height: 2.75rem;
        transition: .16s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background: var(--teal-dark);
        border-color: var(--teal-dark);
        transform: translateY(-1px);
    }
    div.stButton > button[kind="secondary"] {
        border-radius: 13px;
        border-color: #dbe7e5;
        color: var(--teal-dark);
        min-height: 2.8rem;
        background: #ffffff;
        white-space: normal;
        transition: .16s ease;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: var(--accent);
        background: #f1fbf9;
        color: var(--teal-dark);
    }
    [data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1px dashed #b7cfca;
        border-radius: 15px;
        padding: .45rem;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e3ebea;
        border-radius: 16px;
        padding: .75rem .9rem;
        box-shadow: 0 6px 18px rgba(20, 54, 51, .035);
        min-height: 94px;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: .8rem; }
    [data-testid="stMetricValue"] { color: var(--ink); font-size: 1.16rem; font-weight: 700; }
    [data-testid="stExpander"] {
        background: #ffffff;
        border: 1px solid #e3ebea;
        border-radius: 14px;
        overflow: hidden;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border-color: #e3ebea;
        border-radius: 17px;
        box-shadow: 0 6px 18px rgba(20, 54, 51, .035);
    }
    [data-testid="stChatMessage"] {
        width: fit-content;
        max-width: 88%;
        background: transparent;
        border: 0;
        padding: .2rem 0;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        margin-inline-end: auto;
        flex-direction: row-reverse;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        margin-inline-start: auto;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {
        background: #e6f4f1;
        border: 1px solid #d0e9e3;
        border-radius: 18px 18px 5px 18px;
        padding: .8rem 1rem;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stChatMessageContent"] {
        background: #ffffff;
        border: 1px solid #e3ebea;
        border-radius: 5px 18px 18px 18px;
        padding: .95rem 1.1rem;
        box-shadow: 0 7px 20px rgba(20, 54, 51, .045);
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] input {
        border-radius: 13px;
    }
    [data-testid="stTextArea"] textarea {
        background: #ffffff;
        line-height: 1.8;
        min-height: 6rem;
    }
    [data-testid="stSidebar"] [data-testid="stMetric"] {
        min-height: auto;
        padding: .65rem .75rem;
        box-shadow: none;
    }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] { font-size: 1rem; }
    .sidebar-status {
        display: flex;
        align-items: center;
        gap: .55rem;
        padding: .7rem .8rem;
        border: 1px solid #dfe9e7;
        border-radius: 13px;
        background: #ffffff;
        color: #31524d;
        font-size: .85rem;
    }
    .status-dot {
        width: .55rem;
        height: .55rem;
        flex: 0 0 .55rem;
        border-radius: 50%;
        background: var(--accent);
        box-shadow: 0 0 0 3px rgba(20, 184, 166, .12);
    }
    .status-dot-offline {
        background: #94a3a3;
        box-shadow: 0 0 0 3px rgba(100, 119, 119, .12);
    }
    .sidebar-file {
        overflow-wrap: anywhere;
        color: #284541;
        font-size: .88rem;
        font-weight: 600;
        line-height: 1.65;
    }
    @media (max-width: 900px) {
        .block-container { padding-top: 1rem; }
        .welcome-panel { padding: 1.3rem 1.4rem; }
        [data-testid="stChatMessage"] { max-width: 100%; }
    }
    @media (max-width: 600px) {
        .block-container { padding: .8rem .8rem 2rem; }
        h1 { font-size: 1.75rem !important; }
        .welcome-panel { padding: 1.1rem; border-radius: 17px; }
        [data-testid="stMetric"] { min-height: 82px; padding: .55rem; }
        [data-testid="stMetricLabel"] { font-size: .7rem; }
        [data-testid="stMetricValue"] { font-size: .95rem; }
    }
    .block-container { max-width: 1320px; padding-top: 1.25rem; }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 0;
        box-shadow: 1px 0 0 rgba(15, 23, 42, .06);
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .55rem; }
    .brand-lockup {
        padding: .3rem .1rem .75rem;
        border-bottom: 0;
        margin-bottom: .15rem;
    }
    .brand-mark { font-size: 1.35rem; }
    .brand-kicker { margin-top: .3rem; }
    .welcome-panel {
        border: 0;
        border-radius: 18px;
        background: #ffffff;
        padding: 1.25rem 1.6rem;
        margin-bottom: .8rem;
        box-shadow: 0 5px 22px rgba(15, 23, 42, .035);
    }
    .welcome-panel::after { display: none; }
    .welcome-kicker { margin-bottom: .1rem; }
    .welcome-panel h1 { margin: .15rem 0; font-size: 1.8rem !important; }
    .welcome-subtitle { font-size: .92rem; }
    .welcome-tagline { margin-top: .45rem; font-size: .86rem; }
    .section-heading {
        margin: 1rem 0 .45rem;
        font-size: .94rem;
    }
    [data-testid="stMetric"] {
        min-height: 70px;
        padding: .55rem .75rem;
        border: 0;
        border-radius: 12px;
        box-shadow: 0 3px 14px rgba(15, 23, 42, .035);
    }
    [data-testid="stMetricLabel"] { font-size: .74rem; }
    [data-testid="stMetricValue"] { font-size: 1rem; }
    div.stButton > button[kind="primary"],
    div.stButton > button[kind="secondary"] {
        min-height: 2.25rem;
        border-radius: 10px;
        font-size: .88rem;
    }
    [data-testid="stFileUploader"] {
        border: 1px dashed #cbd5e1;
        border-radius: 11px;
        padding: .25rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid #e3ebea;
        border-radius: 15px;
        background: #ffffff;
        box-shadow: 0 5px 18px rgba(15, 23, 42, .035);
        padding: .8rem;
    }
    [data-testid="stChatMessage"] { max-width: 84%; padding: .25rem 0; }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {
        background: #e8f4f2;
        border: 0;
        border-radius: 18px 18px 5px 18px;
        padding: .75rem 1rem;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stChatMessageContent"] {
        background: #ffffff;
        border: 0;
        border-radius: 5px 18px 18px 18px;
        padding: 1rem 1.15rem;
        box-shadow: 0 5px 18px rgba(15, 23, 42, .04);
    }
    [data-testid="stTextArea"] textarea {
        min-height: 5rem;
        border: 1px solid #dce5e4;
        background: #ffffff;
        line-height: 1.8;
    }
    [data-testid="stExpander"] {
        border: 0;
        border-radius: 10px;
        background: rgba(255, 255, 255, .7);
    }
    .source-card {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: .75rem;
        margin: .45rem 0 .2rem;
        padding: .7rem .85rem;
        border-radius: 11px;
        background: #f1f7f6;
        color: #244440;
        font-size: .84rem;
    }
    .source-name { overflow-wrap: anywhere; font-weight: 600; }
    .source-page { flex: 0 0 auto; color: var(--muted); font-size: .78rem; }
    .generated-sentence {
        margin: .55rem 0 1rem;
        padding: 1.1rem 1.25rem;
        border: 1px solid #d5e9e4;
        border-inline-start: 4px solid var(--accent);
        border-radius: 13px;
        background: #f5fbf9;
        color: #173b37;
        font-size: 1.18rem;
        font-weight: 600;
        line-height: 2;
    }
    .research-note { font-size: .82rem; line-height: 1.7; }
    button[kind="primary"] {
        background: var(--teal) !important;
        border: 1px solid var(--teal) !important;
        border-radius: 13px !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        min-height: 2.75rem;
        transition: .16s ease;
    }
    button[kind="primary"]:hover {
        background: var(--accent) !important;
        border-color: var(--accent) !important;
        color: #ffffff !important;
        transform: translateY(-1px);
    }
    button[kind="secondary"] {
        border: 1px solid #d5e5e2 !important;
        border-radius: 13px !important;
        color: var(--teal) !important;
        min-height: 2.5rem;
        transition: .16s ease;
    }
    button[kind="secondary"]:hover {
        border-color: var(--accent) !important;
        background: #effaf8 !important;
        color: var(--teal) !important;
    }
    [data-testid="stRadio"] [role="radiogroup"] { gap: .55rem; }
    [data-testid="stRadio"] label[data-baseweb="radio"] {
        padding: .55rem .85rem;
        border: 1px solid #dce7e5;
        border-radius: 12px;
        background: #ffffff;
    }
    [data-testid="stRadio"] input[type="radio"] {
        accent-color: #0F766E !important;
    }
    [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
        border-color: #0F766E;
        background: #e7f4f2;
        color: #0F766E;
    }
    [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child {
        background: #0F766E !important;
        border-color: #0F766E !important;
    }
    [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) input[type="radio"] {
        accent-color: #0F766E !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] { padding: 1rem; }
    div.stButton > button[kind="primary"],
    div.stButton > button[kind="secondary"],
    [data-testid="stFormSubmitButton"] button {
        min-height: 2.2rem;
        padding: .35rem .85rem;
        border-radius: 10px;
        font-size: .88rem;
        font-weight: 600;
    }
    [data-testid="stFormSubmitButton"] button[kind="primary"] {
        background: var(--teal);
        border-color: var(--teal);
        color: white;
    }
    [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
        background: var(--teal-dark);
        border-color: var(--teal-dark);
    }
    [data-testid="stAlert"][data-baseweb="notification"] {
        border-radius: 12px;
    }
    @media (max-width: 600px) {
        .block-container { padding: .7rem .7rem 1.5rem; }
        .welcome-panel { padding: 1rem; }
        .welcome-panel h1 { font-size: 1.55rem !important; }
        [data-testid="stMetric"] { min-height: 66px; padding: .45rem; }
        [data-testid="stChatMessage"] { max-width: 100%; }
    }
    button[kind="primary"] {
        background: #0F766E !important;
        border-color: #0F766E !important;
        border-radius: 13px !important;
        color: #ffffff !important;
        min-height: 2.75rem !important;
    }
    button[kind="primary"]:hover {
        background: #14B8A6 !important;
        border-color: #14B8A6 !important;
    }
    button[kind="secondary"] {
        border-radius: 13px !important;
        color: #0F766E !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _api_error(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return str(detail or f"API request failed ({response.status_code}).")


def _index_linguistic_corpus(api_url: str) -> dict[str, Any]:
    response = httpx.post(
        f"{api_url}/api/v1/linguistic/corpus/index",
        timeout=ANSWER_TIMEOUT,
    )
    if not response.is_success:
        raise RuntimeError(_api_error(response))
    return response.json()


def _generate_sentence(
    api_url: str,
    letters: str,
    pattern: str,
    top_k: int,
    *,
    compare: bool = False,
) -> dict[str, Any]:
    endpoint = "research/compare" if compare else "generate"
    response = httpx.post(
        f"{api_url}/api/v1/linguistic/{endpoint}",
        json={"required_letters": letters, "pattern": pattern, "top_k": top_k},
        timeout=ANSWER_TIMEOUT,
    )
    if not response.is_success:
        raise RuntimeError(_api_error(response))
    return response.json()


def _generate_llm_only_sentence(
    api_url: str,
    letters: str,
    pattern: str,
) -> dict[str, Any]:
    response = httpx.post(
        f"{api_url}/api/v1/linguistic/llm-only",
        json={"required_letters": letters, "pattern": pattern},
        timeout=ANSWER_TIMEOUT,
    )
    if not response.is_success:
        raise RuntimeError(_api_error(response))
    return response.json()


def _submit_human_evaluation(api_url: str, evaluation: dict[str, Any]) -> None:
    response = httpx.post(
        f"{api_url}/api/v1/linguistic/research/evaluations",
        json=evaluation,
        timeout=ANSWER_TIMEOUT,
    )
    if not response.is_success:
        raise RuntimeError(_api_error(response))


def _get_evaluation_summary(api_url: str) -> list[dict[str, Any]]:
    response = httpx.get(
        f"{api_url}/api/v1/linguistic/research/evaluations/summary",
        timeout=ANSWER_TIMEOUT,
    )
    if not response.is_success:
        raise RuntimeError(_api_error(response))
    results = response.json().get("results")
    if not isinstance(results, list):
        raise ValueError("Evaluation summary response must contain a results list.")
    return results


@st.cache_data(ttl=15, show_spinner=False)
def _api_is_online(api_url: str) -> bool:
    try:
        response = httpx.get(f"{api_url}/health", timeout=3.0)
        response.raise_for_status()
    except (httpx.HTTPError, ValueError):
        return False
    return True


def _show_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        st.caption("No supporting examples were retrieved.")
        return

    for source in sources:
        category = source.get("category", "Example")
        attribution = source.get("source", source.get("filename", ""))
        st.markdown(
            '<div class="source-card" dir="rtl">'
            f'<span class="source-name">{html.escape(str(category))}</span>'
            f'<span class="source-page">{html.escape(str(attribution))}</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.write(source.get("text", ""))


def _show_retrieved_examples(examples: list[dict[str, Any]]) -> None:
    if not examples:
        st.caption("No supporting examples were retrieved.")
        return

    for rank, example in enumerate(examples, start=1):
        st.markdown(f"**Rank:** {rank}")
        st.text(f"Category: {example.get('category') or 'Not provided'}")
        st.text(f"Source: {example.get('source') or 'Not provided'}")
        st.text(f"Semantic similarity: {example['score']:.4f}")
        matched_letters = example.get("required_letters_matched")
        total_letters = example.get("required_letters_total")
        overlap_percent = example.get("letter_overlap_percent")
        if (
            matched_letters is not None
            and total_letters is not None
            and overlap_percent is not None
        ):
            st.text(
                f"Required-letter overlap: {matched_letters}/{total_letters} "
                f"({overlap_percent:.1f}%)"
            )
        final_score = example.get("final_score")
        if final_score is not None:
            st.text(f"Final rank score: {final_score:.4f}")
        st.write(example["text"])
        if rank < len(examples):
            st.divider()


def _show_generated_sentence(sentence: str) -> None:
    st.markdown(
        '<div class="generated-sentence" dir="rtl">'
        f"{html.escape(sentence)}"
        "</div>",
        unsafe_allow_html=True,
    )


def _show_letter_coverage(coverage: float, missing_letters: list[str]) -> None:
    coverage_label = (
        f"{coverage:.0f}%" if float(coverage).is_integer() else f"{coverage:.1f}%"
    )
    st.metric("Letter Coverage", coverage_label)
    if missing_letters:
        st.warning(f"Missing Letters: {'، '.join(missing_letters)}")


def _show_quality_scores(
    quality: dict[str, Any] | None,
    failure_reason: str | None = None,
    failure_diagnostic: str | None = None,
) -> None:
    if quality is None:
        st.info("Quality scores are unavailable for this result.")
        if failure_reason:
            st.caption(f"Quality evaluation failure reason: {failure_reason}")
        if failure_diagnostic:
            with st.expander("Quality evaluator diagnostics"):
                st.code(failure_diagnostic)
        return

    first_row = st.columns(3)
    first_row[0].metric("Linguistic Correctness", f"{quality['linguistic_correctness']}/5")
    first_row[1].metric("Naturalness", f"{quality['naturalness']}/5")
    first_row[2].metric("Originality", f"{quality['originality']}/5")
    st.metric("Semantic Meaningfulness", f"{quality['semantic_meaningfulness']}/5")


def _show_retrieval_diagnostics(
    diagnostics: dict[str, Any] | None,
) -> None:
    if diagnostics is None:
        st.caption("Retrieval diagnostics are unavailable.")
        return

    st.markdown("#### Retrieval Diagnostics")
    first_row = st.columns(2)
    first_row[0].metric("Qdrant Hits", diagnostics["qdrant_hit_count"])
    first_row[1].metric(
        "Supporting Examples",
        diagnostics["supporting_example_count"],
    )
    retrieval_query = diagnostics.get("retrieval_query")
    if retrieval_query is not None:
        st.caption("Full retrieval query sent to Qdrant")
        st.text(retrieval_query)
    if diagnostics.get("empty_reason"):
        st.caption(diagnostics["empty_reason"])


def _show_generation_warnings(
    *,
    originality_warning: bool = False,
    quality_warning: bool = False,
) -> None:
    if originality_warning:
        st.warning(
            "The originality check flagged this sentence. Treat that score as a research finding."
        )
    if quality_warning:
        st.warning(
            "One or more quality metrics are below the recommended threshold."
        )


if "experiment_mode" not in st.session_state:
    st.session_state.experiment_mode = "LLM Only"
elif st.session_state.experiment_mode == "RAG Only":
    st.session_state.experiment_mode = "LLM + RAG"
elif st.session_state.experiment_mode == "LLM vs RAG Comparison":
    st.session_state.experiment_mode = "LLM vs LLM+RAG"
if "experiment_result" not in st.session_state:
    st.session_state.experiment_result = None
if "completed_mode" not in st.session_state:
    st.session_state.completed_mode = None
elif st.session_state.completed_mode == "RAG Only":
    st.session_state.completed_mode = "LLM + RAG"
elif st.session_state.completed_mode == "LLM vs RAG Comparison":
    st.session_state.completed_mode = "LLM vs LLM+RAG"
if "evaluation_summary" not in st.session_state:
    st.session_state.evaluation_summary = None

with st.sidebar:
    st.markdown(
        '<div class="brand-lockup"><div class="brand-mark">Arabic Linguistic Research</div>'
        '<div class="brand-kicker">Generation and retrieval experiments</div></div>',
        unsafe_allow_html=True,
    )
    with st.expander("Research setup", expanded=False):
        api_url = (
            st.text_input(
                "API address",
                value=DEFAULT_API_URL,
                help="Address of the research platform API.",
            )
            .strip()
            .rstrip("/")
        )
        if st.button("Prepare linguistic corpus", use_container_width=True):
            try:
                with st.spinner("Preparing corpus for RAG experiments..."):
                    _index_linguistic_corpus(api_url)
                st.success("The linguistic corpus is ready for experiments.")
            except httpx.HTTPError as exc:
                st.error(f"Could not reach the API: {exc}")
            except (RuntimeError, ValueError, KeyError) as exc:
                st.error(f"Could not prepare the corpus: {exc}")

    api_online = _api_is_online(api_url) if api_url else False
    status_text = "Service ready" if api_online else "Service unavailable"
    status_class = "status-dot" if api_online else "status-dot status-dot-offline"
    st.markdown(
        f'<div class="sidebar-status"><span class="{status_class}"></span>{status_text}</div>',
        unsafe_allow_html=True,
    )
    with st.expander("RAG settings", expanded=False):
        top_k = st.slider("Retrieved examples", min_value=1, max_value=10, value=5)
        if st.button("Test connection", use_container_width=True):
            try:
                health = httpx.get(f"{api_url}/health", timeout=5.0)
                health.raise_for_status()
                _api_is_online.clear()
                st.success("The API is available.")
            except (httpx.HTTPError, ValueError) as exc:
                _api_is_online.clear()
                st.error(f"Could not reach the API: {exc}")

    with st.expander("Research results", expanded=False):
        if st.button("View human evaluation summary", use_container_width=True):
            try:
                st.session_state.evaluation_summary = _get_evaluation_summary(api_url)
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                st.error(f"Could not load evaluation results: {exc}")

st.markdown(
    '<div class="welcome-panel">'
    "<h1>Arabic Linguistic Generation</h1>"
    '<p class="welcome-subtitle" dir="ltr">A research workspace for controlled LLM and RAG experiments</p>'
    '<p class="welcome-tagline">Generate, compare, and evaluate Arabic sentences with clarity.</p>'
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-heading">Experiment mode</div>',
    unsafe_allow_html=True,
)
mode = st.radio(
    "Choose how to generate",
    ["LLM Only", "LLM + RAG", "LLM vs LLM+RAG"],
    horizontal=True,
    key="experiment_mode",
    label_visibility="collapsed",
)

input_columns = st.columns([1.2, 1])
with input_columns[0]:
    letters = st.text_input(
        "Required Arabic letters",
        value="ر ، ي ، س",
        help="Enter the letters that must appear in the generated sentence.",
    )
with input_columns[1]:
    sentence_styles = {
        "Formal Arabic sentence": "عبارة عربية فصيحة",
        "Proverb or wisdom": "مثل أو حكمة",
        "Classical Arabic expression": "تعبير عربي كلاسيكي",
        "Literary sentence": "جملة أدبية",
    }
    selected_style = st.selectbox("Sentence style", list(sentence_styles))
    pattern = sentence_styles[selected_style]

button_labels = {
    "LLM Only": "Generate with LLM Only",
    "LLM + RAG": "Generate with LLM + RAG",
    "LLM vs LLM+RAG": "Compare LLM vs LLM+RAG",
}
run_experiment = st.button(
    button_labels[mode],
    type="primary",
    use_container_width=True,
)

if run_experiment:
    st.session_state.experiment_result = None
    st.session_state.completed_mode = None
    if not letters.strip():
        st.warning("Enter at least one Arabic letter.")
    elif not api_url:
        st.error("Enter the API address in Research setup.")
    else:
        try:
            with st.spinner(button_labels[mode] + "..."):
                if mode == "LLM Only":
                    result = _generate_llm_only_sentence(api_url, letters, pattern)
                elif mode == "LLM + RAG":
                    result = _generate_sentence(
                        api_url, letters, pattern, top_k, compare=False
                    )
                else:
                    result = _generate_sentence(
                        api_url, letters, pattern, top_k, compare=True
                    )
            st.session_state.experiment_result = result
            st.session_state.completed_mode = mode
        except httpx.TimeoutException:
            st.error(
                f"Generation timed out after {ANSWER_TIMEOUT_SECONDS:g} seconds. "
                "Verify that Ollama is running, the configured model is installed, "
                "and the API is reachable."
            )
        except httpx.HTTPError as exc:
            st.error(f"Could not reach the API: {exc}")
        except RuntimeError as exc:
            st.error(f"Generation failed: {exc}")
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"The API returned an unexpected response: {exc}")

result = st.session_state.experiment_result
if result is not None and st.session_state.completed_mode == mode:
    st.markdown("## Results")
    if mode == "LLM vs LLM+RAG":
        baseline_column, rag_column = st.columns(2)
        with baseline_column:
            with st.container(border=True):
                st.markdown("### A · LLM Only")
                st.markdown("#### Generated Sentence")
                _show_generated_sentence(result["baseline_sentence"])
                _show_letter_coverage(
                    result["baseline_letter_coverage_percent"],
                    result["baseline_missing_letters"],
                )
                _show_generation_warnings(
                    originality_warning=result.get("baseline_originality_warning", False),
                    quality_warning=result.get("baseline_quality_warning", False),
                )
                st.markdown("#### Quality Metrics")
                _show_quality_scores(
                    result["baseline_quality"],
                    result.get("baseline_quality_failure_reason"),
                    result.get("baseline_quality_failure_diagnostic"),
                )
                _show_retrieval_diagnostics(
                    result.get("baseline_retrieval_diagnostics")
                )
                st.markdown("#### Supporting Examples")
                _show_sources(result.get("baseline_supporting_examples", []))
        with rag_column:
            with st.container(border=True):
                st.markdown("### B · LLM + RAG")
                st.markdown("#### Generated Sentence")
                _show_generated_sentence(result["rag_sentence"])
                _show_letter_coverage(
                    result["rag_letter_coverage_percent"],
                    result["rag_missing_letters"],
                )
                _show_generation_warnings(
                    originality_warning=result.get("rag_originality_warning", False),
                    quality_warning=result.get("rag_quality_warning", False),
                )
                st.markdown("#### Quality Metrics")
                _show_quality_scores(
                    result["rag_quality"],
                    result.get("rag_quality_failure_reason"),
                    result.get("rag_quality_failure_diagnostic"),
                )
                _show_retrieval_diagnostics(
                    result.get(
                        "rag_retrieval_diagnostics",
                        result.get("retrieval_diagnostics"),
                    )
                )
                st.markdown("#### Retrieved Examples")
                _show_retrieved_examples(
                    result.get(
                        "rag_supporting_examples",
                        result.get("supporting_examples", []),
                    )
                )
        st.caption(
            "Quality metrics are automated estimates and should be interpreted as research aids."
        )

        st.markdown("### Human Evaluation")
        with st.form("human_evaluation_form"):
            evaluator_id = st.text_input("Reviewer name or code (optional)", value="anonymous")
            st.caption("Rate each dimension from 1 (low) to 5 (high).")
            rating_columns = st.columns(4)
            dimensions = [
                ("linguistic_correctness", "Linguistic correctness"),
                ("fluency", "Fluency"),
                ("naturalness", "Naturalness"),
                ("relevance", "Relevance"),
            ]
            baseline_ratings = {}
            rag_ratings = {}
            for index, (field, label) in enumerate(dimensions):
                with rating_columns[index]:
                    st.caption(label)
                    baseline_ratings[field] = st.slider(
                        f"LLM Only · {label}", 1, 5, 3, key=f"baseline_{field}"
                    )
                    rag_ratings[field] = st.slider(
                        f"LLM + RAG · {label}", 1, 5, 3, key=f"rag_{field}"
                    )
            submit_rating = st.form_submit_button("Save Ratings", type="primary")
        if submit_rating:
            evaluation = {
                "experiment_id": result["experiment_id"],
                "evaluator_id": evaluator_id.strip() or "anonymous",
                "required_letters": result["required_letters"],
                "baseline_sentence": result["baseline_sentence"],
                "rag_sentence": result["rag_sentence"],
                "baseline_ratings": baseline_ratings,
                "rag_ratings": rag_ratings,
            }
            try:
                _submit_human_evaluation(api_url, evaluation)
                st.success("Research ratings saved.")
            except (httpx.HTTPError, RuntimeError) as exc:
                st.error(f"Could not save ratings: {exc}")
    else:
        st.markdown("### Generated Sentence")
        _show_generated_sentence(result["sentence"])
        _show_letter_coverage(
            result.get(
                "letter_coverage_percent",
                (result.get("quality") or {}).get("letter_coverage_percent", 0),
            ),
            result.get("missing_letters", []),
        )
        _show_generation_warnings(
            originality_warning=result.get("originality_warning", False),
            quality_warning=result.get("quality_warning", False),
        )
        st.markdown("### Quality Metrics")
        _show_quality_scores(
            result["quality"],
            result.get("quality_failure_reason"),
            result.get("quality_failure_diagnostic"),
        )
        st.caption(
            "Quality metrics are automated estimates and should be interpreted as research aids."
        )
        if mode == "LLM + RAG":
            st.markdown("### Retrieval Diagnostics")
            _show_retrieval_diagnostics(result.get("retrieval_diagnostics"))
            st.markdown("### Retrieved Examples")
            _show_retrieved_examples(result.get("supporting_examples", []))

if st.session_state.evaluation_summary is not None:
    st.markdown("### Human Evaluation Summary")
    if st.session_state.evaluation_summary:
        st.table(st.session_state.evaluation_summary)
    else:
        st.info("No human evaluations have been submitted yet.")
