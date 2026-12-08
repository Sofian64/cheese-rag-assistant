"""Builds the Chroma vector store from fromages.json.

Any existing store is deleted first so that documents are never duplicated.

Usage:
    python retriever_init.py
"""

import json
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHROMA_DIR, DATA_FILE, get_embeddings

# Only documents longer than 2000 characters are split.
SPLIT_THRESHOLD = 2000
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)


def cheese_to_documents(fromage: dict) -> list[Document]:
    """Converts one cheese record into a LangChain Document (text + metadata)."""
    nom = fromage["nom"]
    carac = fromage["caracteristiques"]
    puissance = carac.get("puissance", {})

    base_metadata = {
        "nom": nom,
        "lait": carac.get("lait", ""),
        "region": carac.get("region", ""),
        "departement": carac.get("departement", ""),
        "famille": carac.get("famille", ""),
        "puissance": str(puissance.get("note", "")),
        "fermier": carac.get("fermier", ""),
        "url": fromage.get("url", ""),
    }

    # Main block: structured characteristics. The labels stay in French, like the
    # rest of the corpus, to match the documents already indexed in chroma_db/.
    accords = " | ".join(
        f"{a.get('type', '')} - {a.get('appellation', '')}"
        for a in carac.get("accompagnements", [])
    )
    metadata_text = f"""Fromage: {nom}
Lait: {carac.get('lait')} | Traitement: {carac.get('traitement')} | Famille: {carac.get('famille')} |
Région: {carac.get('region')} | Département: {carac.get('departement')} | Ville: {carac.get('ville')} |
Poids: {carac.get('poids')} | Affinage: {carac.get('affinage')} | Puissance: {puissance.get('note')}/7 - {puissance.get('label')} |
Fermier: {carac.get('fermier')} | Fromages similaires: {', '.join(carac.get('fromages_similaires', []))} |
Mois de dégustation: {', '.join(carac.get('mois_degustation', []))} | Forme: {carac.get('forme')} |
Recettes: {', '.join(carac.get('recettes', []))} |
Accords et accompagnements: {accords}"""
    sections = [metadata_text]

    # Narrative sections, when available.
    for field in ("texte_presentation", "texte_fabrication", "texte_historique", "texte_petit_truc"):
        text = (fromage.get(field) or "").strip()
        if text:
            title = field.replace("texte_", "").replace("_", " ").title()
            sections.append(f"{nom} - {title}:\n{text}")

    full_content = "\n\n".join(sections)
    return [Document(page_content=full_content, metadata={**base_metadata, "type": "full"})]


def build_documents(fromages: list[dict]) -> list[Document]:
    """Converts every record, then splits the documents that are too long."""
    docs = [doc for fromage in fromages for doc in cheese_to_documents(fromage)]
    print(f"Total documents: {len(docs)}")

    chunks = []
    for doc in docs:
        if len(doc.page_content) > SPLIT_THRESHOLD:
            chunks.extend(splitter.split_documents([doc]))
        else:
            chunks.append(doc)
    print(f"Total chunks after splitting: {len(chunks)}")
    return chunks


def main() -> None:
    with open(DATA_FILE, encoding="utf-8") as f:
        fromages = json.load(f)

    chunks = build_documents(fromages)

    if Path(CHROMA_DIR).exists():
        print(f"Deleting existing store: {CHROMA_DIR}")
        shutil.rmtree(CHROMA_DIR)

    print(f"Embedding {len(chunks)} chunks...")
    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )
    print(f"Vector store created in {CHROMA_DIR}")


if __name__ == "__main__":
    main()
