"""Streamlit interface for DocuQuery AI."""
import streamlit as st

from src.rag_pipeline import ask, load_index

st.set_page_config(page_title="DocuQuery AI")
st.title("DocuQuery AI")
st.caption(
    "Ask questions about the company policy documents. "
    "Answers come only from the PDFs. All documents are fictional samples."
)


@st.cache_resource  # load the saved index once, not on every click
def get_index():
    return load_index()


vectordb = get_index()

question = st.text_input("Your question", placeholder="How long does a refund take?")

if st.button("Ask") and question.strip():
    with st.spinner("Searching the documents..."):
        answer, sources = ask(question, vectordb)

    st.subheader("Answer")
    st.write(answer)

    # Only show sources when the model actually found an answer
    if "could not find" not in answer.lower():
        st.subheader("Sources")
        for name, page in sources:
            st.write(f"- {name}, page {page}")