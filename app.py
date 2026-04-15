import streamlit as st

from main import run_pipeline


st.set_page_config(page_title="HDLR", page_icon="H", layout="wide")

st.title("Hallucination Detection in LLM Responses")
st.caption("Generate an answer, extract factual claims, retrieve evidence, and score how grounded the response is.")

with st.sidebar:
    st.header("How to use")
    st.write("1. Enter a query for the model.")
    st.write("2. Optionally paste a response if you want to verify custom text.")
    st.write("3. Run the checker to inspect claim-level evidence and the final verdict.")

query = st.text_input(
    "Query",
    value="Tell me about Albert Einstein",
    placeholder="Ask for a biography, event, invention, or any factual topic",
)

custom_response = st.text_area(
    "Optional response override",
    placeholder="Paste an LLM response here if you want to verify it directly instead of generating a new one.",
    height=180,
)

run_clicked = st.button("Run Hallucination Check", type="primary", use_container_width=True)

if run_clicked:
    if not query.strip():
        st.error("Enter a query first.")
    else:
        try:
            with st.spinner("Running the verification pipeline..."):
                result = run_pipeline(query.strip(), response_override=custom_response.strip() or None)
        except Exception as exc:
            st.error(str(exc))
            st.stop()

        st.subheader("Overview")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Verdict", result["verdict"].title())
        metric_cols[1].metric("Score", f"{result['score']:.2f}")
        metric_cols[2].metric("Main Entity", result["main_entity"])
        metric_cols[3].metric("Claims", len(result["claims"]))

        summary = result["summary"]
        summary_cols = st.columns(4)
        summary_cols[0].metric("Entailment", summary["entailment"])
        summary_cols[1].metric("Neutral", summary["neutral"])
        summary_cols[2].metric("Contradiction", summary["contradiction"])
        summary_cols[3].metric("No Evidence", summary["no_evidence"])

        evidence_summary = result["evidence_summary"]
        evidence_cols = st.columns(2)
        evidence_cols[0].metric("Evidence Coverage", f"{evidence_summary['evidence_coverage']:.0%}")
        evidence_cols[1].metric("Pages Found", f"{evidence_summary['with_page']}/{evidence_summary['total']}")

        if result["error"]:
            st.warning(result["error"])

        st.subheader("LLM Response")
        st.write(result["response"] or "No response available.")

        st.subheader("Claim Verification")
        if not result["verifications"]:
            st.info("No verifiable claims were extracted from the response.")

        for index, item in enumerate(result["verifications"], start=1):
            with st.expander(f"Claim {index}: {item['label'].title()}"):
                st.write(f"**Claim:** {item['claim']}")
                st.write(f"**Evidence:** {item['evidence'] or 'No evidence found'}")
                st.write(f"**Wikipedia Page:** {item['page_title'] or 'Not available'}")
                st.write(f"**Retrieved With:** {item['source_query'] or 'Not available'}")
                st.write(f"**Search Results:** {', '.join(item['search_results']) or 'None'}")
