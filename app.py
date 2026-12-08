"""Streamlit interface for the cheese assistant.

Usage:
    streamlit run app.py
"""

import streamlit as st

from config import LLM_MODEL

st.set_page_config(page_title="Cheese Assistant (RAG)", page_icon="🧀")


@st.cache_resource(show_spinner="Loading the embedding model and the vector store...")
def get_chain(mode):
    from llm import build_chain

    return build_chain(mode)


st.title("🧀 Cheese Assistant")
st.caption(
    "Question answering over 736 French cheeses, based on the leguidedufromage.com records. "
    "Ask in English or French."
)

mode = st.radio(
    "Prompt mode",
    ["robust", "simple"],
    format_func=str.capitalize,
    horizontal=True,
    help="Robust: scoped prompt with refusals and prompt-injection protection. Simple: minimal prompt.",
)
rag_chain = get_chain(mode)

with st.form("question_form"):
    question = st.text_input("Ask a question about cheese")
    submitted = st.form_submit_button("Search")

if submitted:
    question = question.strip()
    if not question:
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner("Retrieving documents and generating the answer..."):
        try:
            result = rag_chain.invoke(question)
        except Exception as e:  # Ollama not running, model missing, etc.
            st.error(
                f"Could not generate an answer: {e}\n\n"
                f"Make sure Ollama is running (`ollama serve`) and the model is installed "
                f"(`ollama pull {LLM_MODEL}`)."
            )
            st.stop()

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader(f"Sources ({len(result['docs'])} chunks)")
    for i, doc in enumerate(result["docs"], start=1):
        name = doc.metadata.get("nom", "Unknown")
        with st.expander(f"{i}. {name}"):
            url = doc.metadata.get("url")
            if url:
                st.markdown(f"[View the original record]({url})")
            st.text(doc.page_content)
