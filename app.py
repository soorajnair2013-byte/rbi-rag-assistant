import streamlit as st

from src.generate import answer

st.set_page_config(page_title="RBI Regulations Assistant", page_icon="🏦")
st.title("RBI Regulations Assistant")
st.caption("Answers come only from 14 RBI Directions and circulars, with the source page shown. Not legal advice.")

EXAMPLES = [
    "What is the maximum dividend as a share of PAT for regional rural banks?",
    "What is the contactless card limit without PIN?",
    "What is the tenure of an Internal Ombudsman?",
    "What is the minimum net worth for a small finance bank to become a universal bank?",
]

if "question" not in st.session_state:
    st.session_state.question = ""


@st.cache_data(show_spinner=False)
def cached_answer(q: str, k: int):
    return answer(q, k=k)


with st.sidebar:
    st.header("Try an example")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.question = ex
    k = st.slider("Passages sent to the LLM", 3, 8, 5)

question = st.text_input("Ask a question about the documents", key="question")

if question:
    with st.spinner("Searching and answering..."):
        try:
            out = cached_answer(question, k)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    st.subheader("Answer")
    st.write(out["answer"])

    st.subheader("Sources")
    for i, c in enumerate(out["sources"], start=1):
        pages = f"p.{c['page_start']}" if c["page_start"] == c["page_end"] else f"pp.{c['page_start']}-{c['page_end']}"
        with st.expander(f"[{i}] {c['doc_title']} ({pages})"):
            st.write(c["text"])