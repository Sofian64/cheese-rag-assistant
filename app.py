import streamlit as st

@st.cache_resource
def get_retriever():
    from llm import retriever
    return retriever

@st.cache_resource
def get_chain(mode):
    from llm import build_chain
    return build_chain(mode)

retriever = get_retriever()

st.title("RAG leguidedufromage.com")

mode = st.radio(
    "Mode du système",
    ["robuste", "simple"],
    format_func=lambda m: "Robuste" if m == "robuste" else "Simple",
    horizontal=True,
)

rag_chain = get_chain(mode)

question = st.text_input("Posez votre question sur les fromages !!")
if st.button("Rechercher"):
    contexte = retriever.invoke(question)
    st.write("Contexte : ")
    st.write(contexte)
    reponse = rag_chain.invoke(question)
    st.write("Réponse :")
    st.write(reponse)
