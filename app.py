"""Interface Streamlit de l'assistant fromages.

Usage :
    streamlit run app.py
"""

import streamlit as st

from config import LLM_MODEL

st.set_page_config(page_title="Assistant fromages (RAG)", page_icon="🧀")


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings et de la base...")
def get_chain(mode):
    from llm import build_chain

    return build_chain(mode)


st.title("🧀 Assistant fromages")
st.caption("Questions-réponses sur 736 fromages français, à partir des fiches de leguidedufromage.com.")

mode = st.radio(
    "Mode du système",
    ["robuste", "simple"],
    format_func=lambda m: "Robuste" if m == "robuste" else "Simple",
    horizontal=True,
    help="Robuste : prompt avec périmètre, refus et protection contre l'injection. Simple : prompt minimal.",
)
rag_chain = get_chain(mode)

with st.form("question_form"):
    question = st.text_input("Posez votre question sur les fromages")
    submitted = st.form_submit_button("Rechercher")

if submitted:
    question = question.strip()
    if not question:
        st.warning("Veuillez saisir une question.")
        st.stop()

    with st.spinner("Recherche et génération de la réponse..."):
        try:
            result = rag_chain.invoke(question)
        except Exception as e:  # Ollama arrêté, modèle absent, etc.
            st.error(
                f"Impossible de générer la réponse : {e}\n\n"
                f"Vérifiez qu'Ollama est lancé (`ollama serve`) et que le modèle est installé "
                f"(`ollama pull {LLM_MODEL}`)."
            )
            st.stop()

    st.subheader("Réponse")
    st.write(result["answer"])

    st.subheader(f"Sources ({len(result['docs'])} extraits)")
    for i, doc in enumerate(result["docs"], start=1):
        nom = doc.metadata.get("nom", "Inconnu")
        with st.expander(f"{i}. {nom}"):
            url = doc.metadata.get("url")
            if url:
                st.markdown(f"[Voir la fiche]({url})")
            st.text(doc.page_content)
