import warnings
import html

warnings.filterwarnings("ignore")

import pandas as pd
import streamlit as st

from agents import build_supervisor
from agents.citation_generator import CitationGenerator 
from rag.generation.answer_generator import AnswerGenerator
from rag.retrieval.version_aware_retriever import VersionAwareRetriever


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ReliableRAG AI 2.0",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXAMPLES = {
    "Normal question": "How do I define a path operation in FastAPI?",
    "Page changed over versions": (
        "How do I add example data to a Pydantic model schema?"
    ),
    "Off-topic (should refuse)": "What is the best pizza recipe?",
    "Near-domain (should refuse)": (
        "How do I train a neural network in PyTorch?"
    ),
}

AGENT_STAGES = [
    {
        "name": "Supervisor Agent",
        "description": "Receives the question and coordinates the workflow.",
        "keywords": ["supervisor"],
        "number": "01",
    },
    {
        "name": "Retrieval Agent",
        "description": "Searches the knowledge base for relevant documentation.",
        "keywords": ["retrieval", "retriever"],
        "number": "02",
    },
    {
        "name": "Verification Agent",
        "description": "Checks evidence, document versions and conflicts.",
        "keywords": ["verification", "verifier"],
        "number": "03",
    },
    {
        "name": "Response Agent",
        "description": "Produces a grounded answer or refuses when evidence is weak.",
        "keywords": ["response", "answer", "generation", "generator"],
        "number": "04",
    },
]


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    /* Overall application */
    [data-testid="stAppViewContainer"] {
        background: #F5F7FB;
        color: #172033;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E6EAF0;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #172033;
    }

    /* Main heading */
    .main-heading {
        font-size: 2.15rem;
        font-weight: 750;
        letter-spacing: -1px;
        color: #172033;
        margin-bottom: 0.15rem;
    }

    .main-subtitle {
        color: #68758A;
        font-size: 0.98rem;
        margin-bottom: 1.5rem;
    }

    .section-heading {
        font-size: 1.22rem;
        font-weight: 700;
        color: #172033;
        margin-top: 1rem;
        margin-bottom: 0.2rem;
    }

    /* Brand label */
    .brand-label {
        color: #2563EB;
        font-size: 0.78rem;
        font-weight: 750;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }

    /* Cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #E4E9F1;
        border-radius: 13px;
        background: #FFFFFF;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 9px;
        font-weight: 600;
        min-height: 2.55rem;
        border: 1px solid #DCE3ED;
    }

    .stButton > button[kind="primary"] {
        background: #2563EB;
        border-color: #2563EB;
        color: white;
    }

    .stButton > button[kind="primary"]:hover {
        background: #1D4ED8;
        border-color: #1D4ED8;
    }

    /* Input fields */
    .stTextInput input,
    .stTextArea textarea {
        border-radius: 9px;
        border-color: #DCE3ED;
    }

    /* Metrics */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E7EBF2;
        padding: 14px;
        border-radius: 11px;
    }

    [data-testid="stMetricLabel"] {
        color: #64748B;
    }

    [data-testid="stMetricValue"] {
        color: #172033;
        font-weight: 750;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #E4E9F1;
        border-radius: 10px;
    }

    /* Dividers */
    hr {
        border-color: #E7EBF2;
    }

    /* Workflow stage */
    .agent-number {
        color: #2563EB;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 1px;
    }

    .agent-title {
        color: #172033;
        font-size: 0.95rem;
        font-weight: 700;
        margin-top: 5px;
    }

    .agent-description {
        color: #718096;
        font-size: 0.78rem;
        line-height: 1.45;
        margin-top: 5px;
        min-height: 48px;
    }

    /* Footer */
    .app-footer {
        text-align: center;
        color: #8994A5;
        font-size: 0.78rem;
        padding-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_resource(show_spinner="Loading ReliableRAG AI...")
def get_supervisor():
    return build_supervisor(
        VersionAwareRetriever(),
        AnswerGenerator(),
    )


def set_query(text: str):
    st.session_state["query"] = text


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_trace_events(state):
    return list(getattr(state, "trace", None) or [])


def get_agent_event_count(events, keywords):
    count = 0

    for event in events:
        agent_name = str(getattr(event, "agent", "")).lower()

        if any(keyword in agent_name for keyword in keywords):
            count += 1

    return count


def show_section_heading(title, subtitle=None):
    st.markdown(
        f'<div class="section-heading">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )

    if subtitle:
        st.caption(subtitle)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="brand-label">AI DOCUMENTATION ASSISTANT</div>',
        unsafe_allow_html=True,
    )

    st.title("🛡️ ReliableRAG")
    st.caption("Reliable answers backed by verified documentation.")

    st.divider()

    st.subheader("Retrieval settings")

    top_k = st.slider(
        "Documents to retrieve (top-k)",
        min_value=3,
        max_value=8,
        value=5,
        help="Controls how many documents are retrieved for a question.",
    )

    st.divider()

    st.subheader("Agent workflow")

    st.caption("Your question passes through four stages:")

    for stage in AGENT_STAGES:
        st.markdown(
            f"**{stage['number']} · {stage['name']}**"
        )
        st.caption(stage["description"])

    st.divider()

    st.subheader("Quick examples")

    for label, question in EXAMPLES.items():
        st.button(
            label,
            key=f"example_{label}",
            use_container_width=True,
            on_click=set_query,
            args=(question,),
        )

    st.divider()

    st.caption("ReliableRAG AI 2.0 · Version-aware RAG")


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="brand-label">TRUSTWORTHY AI KNOWLEDGE ASSISTANT</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-heading">ReliableRAG AI 2.0</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="main-subtitle">
        Ask documentation questions. Receive verified, version-aware
        answers with supporting evidence and reliability insights.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# QUERY INPUT
# ============================================================

show_section_heading(
    "Ask your question",
    "Ask about supported technical documentation.",
)

with st.form("question_form", clear_on_submit=False):

    query = st.text_input(
        "Question",
        key="query",
        placeholder="e.g. How do I define a path operation in FastAPI?",
        label_visibility="collapsed",
    )

    submitted = st.form_submit_button(
        "Ask ReliableRAG  →",
        type="primary",
        use_container_width=True,
    )


if submitted:

    if not query or len(query.strip()) < 3:
        st.warning("Please enter a question containing at least 3 characters.")

    else:
        try:
            supervisor = get_supervisor()

            with st.spinner(
                "ReliableRAG agents are processing and verifying your question..."
            ):
                result = supervisor.run(
                    query.strip(),
                    top_k=top_k,
                )

            st.session_state["state"] = result
            st.session_state["last_question"] = query.strip()

        except Exception as error:
            st.error(
                "The application could not complete the request. "
                "Please check the backend and agent configuration."
            )
            st.exception(error)


# ============================================================
# RESULTS
# ============================================================

state = st.session_state.get("state")


if state is not None:

    st.divider()

    # --------------------------------------------------------
    # ANSWER STATUS
    # --------------------------------------------------------

    mode = getattr(state, "mode", "unknown")

    if mode == "answer":
        st.success("Verified answer: sufficient evidence was found.")

    elif mode == "hedge":
        st.warning(
            "Cautious answer: some evidence is uncertain. "
            "Please verify the answer against the official documentation."
        )

    else:
        st.error(
            "Refused: the system did not find sufficient reliable evidence."
        )

    if getattr(state, "error", None):
        st.error(f"Pipeline error: {state.error}")

    # --------------------------------------------------------
    # VERIFICATION DATA
    # --------------------------------------------------------

    verification = getattr(state, "verification", None) or {}

    if not isinstance(verification, dict):
        verification = {}

    score_value = getattr(state, "reliability_score", None)
    reliability_label = getattr(state, "reliability_label", "Not available")

    if score_value is not None:
        score = safe_float(score_value)
        score = min(max(score, 0.0), 1.0)
        score_percent = score * 100
    else:
        score = None
        score_percent = None

    latest_version = verification.get("latest") or "Not identified"

    # --------------------------------------------------------
    # RELIABILITY OVERVIEW
    # --------------------------------------------------------

    show_section_heading(
        "Reliability overview",
        "A summary of the evidence and verification results.",
    )

    metric_columns = st.columns(4)

    with metric_columns[0]:
        with st.container(border=True):
            st.caption("Overall reliability")

            if score_percent is not None:
                st.metric(
                    "Score",
                    f"{score_percent:.1f}%",
                    delta=str(reliability_label),
                    delta_color="off",
                )
                st.progress(score)
            else:
                st.metric("Score", "N/A")

    with metric_columns[1]:
        with st.container(border=True):
            st.caption("Relevance")
            st.metric(
                "Relevance score",
                f"{safe_float(verification.get('relevance')):.2f}",
            )

    with metric_columns[2]:
        with st.container(border=True):
            st.caption("Best similarity")
            st.metric(
                "Similarity",
                f"{safe_float(verification.get('best_similarity')):.2f}",
            )

    with metric_columns[3]:
        with st.container(border=True):
            st.caption("Latest version")
            st.markdown(f"### {html.escape(str(latest_version))}")
            st.caption("From verification results")

    extra_columns = st.columns(3)

    with extra_columns[0]:
        st.metric(
            "Pages changed",
            len(verification.get("changes", [])),
        )

    with extra_columns[1]:
        st.metric(
            "Duplicates collapsed",
            getattr(state, "duplicates_collapsed", 0),
        )

    with extra_columns[2]:
        st.metric(
            "Retries",
            getattr(state, "retries", 0),
        )

    st.caption(f"Execution mode: {mode}")

    # --------------------------------------------------------
    # VERSION WARNINGS
    # --------------------------------------------------------

    changes = verification.get("changes", [])

    if changes:
        show_section_heading("Version changes detected")

        for change in changes:
            source = CitationGenerator.short_source(change["source"])

            st.warning(
                f"**{source}** changed between versions. "
                f"{change['unchanged_pct']}% of the compared text remains "
                f"unchanged. Older tutorials may no longer be accurate. "
                f"The answer uses {change['latest']}."
            )

    if verification.get("conflict"):
        versions = ", ".join(verification.get("versions", []))

        st.warning(
            f"Multiple document versions were retrieved: {versions}. "
            f"The latest version is {latest_version}."
        )

    elif verification.get("outdated_sources"):
        st.info(
            f"{len(verification['outdated_sources'])} retrieved "
            "source(s) are from older versions."
        )

    # --------------------------------------------------------
    # AGENT WORKFLOW
    # --------------------------------------------------------

    st.divider()

    show_section_heading(
        "Agent workflow",
        "The four stages of the ReliableRAG processing pipeline.",
    )

    trace_events = get_trace_events(state)

    workflow_columns = st.columns(4)

    for index, stage in enumerate(AGENT_STAGES):

        event_count = get_agent_event_count(
            trace_events,
            stage["keywords"],
        )

        with workflow_columns[index]:
            with st.container(border=True):

                st.markdown(
                    f'<div class="agent-number">STAGE {stage["number"]}</div>',
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f'<div class="agent-title">{html.escape(stage["name"])}</div>',
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f'<div class="agent-description">'
                    f'{html.escape(stage["description"])}</div>',
                    unsafe_allow_html=True,
                )

                if event_count:
                    st.success(f"{event_count} trace event(s) recorded.")
                else:
                    st.caption("No matching trace event identified.")

    # --------------------------------------------------------
    # ANSWER AND RELIABILITY REPORT
    # --------------------------------------------------------

    st.divider()

    left_column, right_column = st.columns([1.8, 1])

    with left_column:

        show_section_heading(
            "Generated answer",
            "The response produced by the ReliableRAG pipeline.",
        )

        with st.container(border=True):
            answer = getattr(state, "answer", None)

            if answer:
                st.markdown(answer)
            else:
                st.info("No generated answer was returned.")

    with right_column:

        show_section_heading(
            "Reliability report",
            "Details behind the system's assessment.",
        )

        with st.container(border=True):

            st.markdown(f"**Status:** {reliability_label}")

            st.markdown(f"**Mode:** {mode}")

            st.markdown(
                f"**Latest version:** {latest_version}"
            )

            st.markdown(
                f"**Retries:** {getattr(state, 'retries', 0)}"
            )

            st.markdown(
                f"**Changed pages:** {len(changes)}"
            )

    # --------------------------------------------------------
    # SOURCES
    # --------------------------------------------------------

    st.divider()

    documents = getattr(state, "documents", None) or []

    show_section_heading(
        "Retrieved source documents",
        f"{len(documents)} document(s) returned by retrieval.",
    )

    if documents:

        source_rows = []

        for index, document in enumerate(documents, start=1):

            if document.is_versioned:
                version_status = (
                    "Latest" if document.is_latest else "Outdated"
                )
            else:
                version_status = "Not versioned"

            versions = CitationGenerator.sorted_versions(
                document.also_in_versions
            )

            source_rows.append(
                {
                    "No.": index,
                    "Source": CitationGenerator.short_source(
                        document.source
                    ),
                    "Version": document.version or "-",
                    "Status": version_status,
                    "Similarity": round(
                        safe_float(document.similarity), 3
                    ),
                    "Reliability": round(
                        safe_float(document.reliability), 3
                    ),
                    "Also in": ", ".join(versions) or "-",
                }
            )

        st.dataframe(
            pd.DataFrame(source_rows),
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("View individual source details"):

            for index, document in enumerate(documents, start=1):

                source_title = CitationGenerator.short_source(
                    document.source
                )

                with st.container(border=True):

                    st.markdown(
                        f"**{index}. {html.escape(str(source_title))}**"
                    )

                    col_a, col_b, col_c = st.columns(3)

                    col_a.caption(
                        f"Version: {document.version or '-'}"
                    )

                    col_b.caption(
                        f"Similarity: {safe_float(document.similarity):.3f}"
                    )

                    col_c.caption(
                        f"Reliability: {safe_float(document.reliability):.3f}"
                    )

    else:
        st.info("No source documents were retrieved.")

    # --------------------------------------------------------
    # CITATIONS AND REPORT
    # --------------------------------------------------------

    st.divider()

    show_section_heading(
        "Citations and verification details",
        "Review the citation and reliability information produced by the pipeline.",
    )

    with st.expander("Open complete citation and reliability report"):

        report = CitationGenerator.report(state)

        st.code(report, language="text")

    # --------------------------------------------------------
    # AGENT TRACE
    # --------------------------------------------------------

    with st.expander("Detailed agent execution trace"):

        show_all = st.checkbox(
            "Show internal completed events",
            value=False,
        )

        visible_events = [
            event
            for event in trace_events
            if show_all or event.action != "completed"
        ]

        if visible_events:

            trace_rows = [
                {
                    "Agent": event.agent,
                    "Action": event.action,
                    "Details": event.detail,
                    "Duration (ms)": event.duration_ms,
                }
                for event in visible_events
            ]

            st.dataframe(
                pd.DataFrame(trace_rows),
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.info("No matching agent trace events to display.")


# ============================================================
# DOCUMENT UPLOAD INTERFACE
# ============================================================

st.divider()

show_section_heading(
    "Document upload",
    "Upload documentation files for a future knowledge-base integration.",
)

with st.container(border=True):

    st.markdown("### 📁 Add your documentation")

    st.caption(
        "Choose PDF, DOCX, TXT or Markdown files. "
        "This interface currently previews the selected files only; "
        "it does not add them to the RAG knowledge base."
    )

    uploaded_files = st.file_uploader(
        "Select documentation files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        help="Document ingestion requires a connected backend upload workflow.",
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} file(s) selected."
        )

        upload_rows = []

        for file in uploaded_files:

            upload_rows.append(
                {
                    "Filename": file.name,
                    "Type": file.type or "Unknown",
                    "Size (KB)": round(file.size / 1024, 2),
                }
            )

        st.dataframe(
            pd.DataFrame(upload_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.info(
            "Files are selected for preview only. "
            "No documents have been ingested or uploaded to the backend."
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="app-footer">
        ReliableRAG AI 2.0 · Agentic Trustworthy Knowledge Assistant
        <br>
        Version-aware retrieval · Evidence verification · Grounded responses
    </div>
    """,
    unsafe_allow_html=True,
)
