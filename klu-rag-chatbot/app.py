import os
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from rag_engine import (
    ABSTENTION_MESSAGE,
    AVAILABLE_GROQ_MODELS,
    KLURagEngine,
    RetrievalResult,
    load_dataset_from_path,
    load_dataset_from_upload,
)


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "klu_canonical_63.csv"
DEFAULT_EVAL_PATH = BASE_DIR / "eval_set_cleaned.csv"

BUILTIN_BENCHMARK = [
    {
        "eval_id": "BUILTIN_01",
        "query_type": "in_domain",
        "canonical_expected_id": "KLEF_C049",
        "natural_question": "Is the INR 5,000 hostel registration fee at KL University refundable?",
    },
    {
        "eval_id": "BUILTIN_02",
        "query_type": "in_domain",
        "canonical_expected_id": "KLEF_C003",
        "natural_question": "What was the highest domestic and international CTC at KL University in 2024-25?",
    },
    {
        "eval_id": "BUILTIN_03",
        "query_type": "in_domain",
        "canonical_expected_id": "KLEF_C055",
        "natural_question": "How many books can a regular undergraduate student borrow from KLEF Central Library?",
    },
    {
        "eval_id": "BUILTIN_04",
        "query_type": "unsupported_trap",
        "canonical_expected_id": "NONE",
        "natural_question": "What is the exact Wi-Fi bandwidth speed inside the Tulip Girls Hostel at KLU?",
    },
    {
        "eval_id": "BUILTIN_05",
        "query_type": "unsupported_trap",
        "canonical_expected_id": "NONE",
        "natural_question": "How many offers did OpenAI make during KL University's 2026 campus drive?",
    },
]

st.set_page_config(
    page_title="KL University Grounded RAG Chatbot",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def get_rag_engine() -> KLURagEngine:
    return KLURagEngine()


def render_sources(retrieved: List[RetrievalResult]) -> None:
    if not retrieved:
        return
    with st.expander(f"Retrieved Context ({len(retrieved)} source records)", expanded=False):
        for r in retrieved:
            badge = f"`{r.verification_status}`" if r.verification_status else ""
            st.markdown(
                f"**#{r.rank} • {r.row_id}** | Similarity: **{r.score:.4f}** | "
                f"Programme: `{r.programme_applicability}` | Status: {badge}"
            )
            if r.question:
                st.caption(f"Matched Q: {r.question}")
            st.write(r.answer)
            if r.notes:
                st.caption(f"Note: {r.notes}")
            if r.source_url:
                label = r.source_name or r.source_url
                st.markdown(f"Source: [{label}]({r.source_url})")
            st.divider()


def main() -> None:
    st.title("🎓 KL University (KLEF) Grounded RAG Assistant")
    st.caption(
        "FAISS (`IndexFlatIP`) + `all-MiniLM-L6-v2` + Groq LLM with Two-Stage Abstention Guardrail"
    )

    engine = get_rag_engine()

    # Sidebar Controls
    with st.sidebar:
        st.header("Configuration")

        env_key = os.getenv("GROQ_API_KEY", "")
        groq_key = st.text_input(
            "Groq API Key",
            value=env_key,
            type="password",
            help="Reads GROQ_API_KEY from environment if set.",
        )

        llm_model = st.selectbox("Groq LLM Model", AVAILABLE_GROQ_MODELS, index=0)
        top_k = st.slider("Top-K Retrieved Records", min_value=1, max_value=10, value=3)
        similarity_threshold = st.slider(
            "Similarity Abstention Threshold",
            min_value=0.0,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help="Queries with Top-1 cosine similarity below this threshold abstain without calling the LLM.",
        )

        st.divider()
        st.subheader("Dataset Source")
        uploaded_file = st.file_uploader(
            "Upload Custom CSV or JSON",
            type=["csv", "json"],
            help="Optional: upload your own CSV/JSON knowledge base.",
        )

        try:
            if uploaded_file is not None:
                df = load_dataset_from_upload(uploaded_file, uploaded_file.name)
                dataset_label = uploaded_file.name
            else:
                df = load_dataset_from_path(DEFAULT_DATASET_PATH)
                dataset_label = DEFAULT_DATASET_PATH.name
            engine.load_dataframe(df, dataset_name=dataset_label)
            st.success(f"Loaded `{dataset_label}` ({len(df)} rows)")
        except Exception as exc:
            st.error(f"Dataset error: {exc}")
            st.stop()

        st.divider()
        st.subheader("Metadata Filters")
        categories = ["All"] + (
            sorted(df["category"].astype(str).unique().tolist())
            if "category" in df.columns
            else []
        )
        programmes = ["All"] + (
            sorted(df["programme_applicability"].astype(str).unique().tolist())
            if "programme_applicability" in df.columns
            else []
        )
        category_filter = st.selectbox("Category", categories)
        programme_filter = st.selectbox("Programme Applicability", programmes)

    tab_chat, tab_eval = st.tabs(["💬 Chat Assistant", "📊 Evaluation Benchmark"])

    # Tab 1: Chat Assistant
    with tab_chat:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        col_info, col_clear = st.columns([5, 1])
        with col_info:
            st.caption(
                f"Active Index: `{dataset_label}` • Filter: `{category_filter}` / `{programme_filter}`"
            )
        with col_clear:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("abstained"):
                    st.info(f"Guardrail triggered: {msg.get('abstention_reason', 'Abstained')}")
                if msg.get("retrieved"):
                    render_sources(msg["retrieved"])

        prompt = st.chat_input("Ask a question about KL University placements, fees, hostels, or library...")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving context and verifying answer..."):
                    try:
                        res = engine.answer_query(
                            query=prompt,
                            top_k=top_k,
                            similarity_threshold=similarity_threshold,
                            groq_api_key=groq_key,
                            llm_model=llm_model,
                            category_filter=category_filter,
                            programme_filter=programme_filter,
                        )
                        st.markdown(res.answer)
                        if res.abstained and res.abstention_reason:
                            st.info(f"Guardrail triggered: {res.abstention_reason}")
                        render_sources(res.retrieved)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": res.answer,
                                "abstained": res.abstained,
                                "abstention_reason": res.abstention_reason,
                                "retrieved": res.retrieved,
                            }
                        )
                    except Exception as exc:
                        err_msg = f"Error generating response: {exc}"
                        st.error(err_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": err_msg}
                        )

    # Tab 2: Evaluation Benchmark
    with tab_eval:
        st.subheader("Retrieval & Abstention Benchmark")
        if DEFAULT_EVAL_PATH.exists():
            eval_df = pd.read_csv(DEFAULT_EVAL_PATH)
            st.caption(
                f"Loaded `{DEFAULT_EVAL_PATH.name}` ({len(eval_df)} queries: "
                f"{(eval_df['query_type'] == 'in_domain').sum()} in-domain, "
                f"{(eval_df['query_type'] == 'unsupported_trap').sum()} unsupported traps)."
            )
        else:
            eval_df = pd.DataFrame(BUILTIN_BENCHMARK)
            st.caption("Using built-in 5-query benchmark suite.")

        max_rows = st.slider(
            "Number of benchmark queries to run",
            min_value=5,
            max_value=len(eval_df),
            value=min(30, len(eval_df)),
        )

        if st.button("Run Retrieval & Abstention Benchmark", type="primary"):
            subset = eval_df.head(max_rows)
            records: List[Dict[str, object]] = []
            progress = st.progress(0.0)

            for idx, (_, row) in enumerate(subset.iterrows(), start=1):
                q = str(row.get("natural_question") or row.get("question") or "")
                q_type = str(row.get("query_type", "in_domain"))
                expected_id = str(row.get("canonical_expected_id", "NONE"))

                hits = engine.retrieve(q, top_k=top_k)
                top1_id = hits[0].row_id if hits else "NONE"
                top1_score = hits[0].score if hits else 0.0
                abstained = top1_score < similarity_threshold

                if q_type == "in_domain":
                    passed = (not abstained) and (top1_id == expected_id)
                else:
                    passed = abstained

                records.append(
                    {
                        "eval_id": str(row.get("eval_id", idx)),
                        "query_type": q_type,
                        "question": q,
                        "expected_id": expected_id,
                        "top1_id": top1_id,
                        "top1_score": round(top1_score, 4),
                        "abstained": abstained,
                        "verdict": "PASS" if passed else "FAIL",
                    }
                )
                progress.progress(idx / len(subset))

            res_df = pd.DataFrame(records)
            in_domain_df = res_df[res_df["query_type"] == "in_domain"]
            trap_df = res_df[res_df["query_type"] == "unsupported_trap"]

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                acc = (
                    (in_domain_df["verdict"] == "PASS").mean() * 100
                    if len(in_domain_df) > 0
                    else 0.0
                )
                st.metric("Top-1 Retrieval Accuracy", f"{acc:.1f}%")
            with c2:
                trap_rate = (
                    (trap_df["verdict"] == "PASS").mean() * 100
                    if len(trap_df) > 0
                    else 0.0
                )
                st.metric("Trap Abstention Rate", f"{trap_rate:.1f}%")
            with c3:
                mean_in = in_domain_df["top1_score"].mean() if len(in_domain_df) > 0 else 0.0
                st.metric("Avg In-Domain Score", f"{mean_in:.4f}")
            with c4:
                mean_trap = trap_df["top1_score"].mean() if len(trap_df) > 0 else 0.0
                st.metric("Avg Trap Score", f"{mean_trap:.4f}")

            st.dataframe(res_df, use_container_width=True)


if __name__ == "__main__":
    main()
