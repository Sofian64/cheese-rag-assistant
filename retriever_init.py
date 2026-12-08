"""Construit la base vectorielle Chroma à partir de fromages.json.

La base existante est supprimée avant reconstruction pour éviter les doublons.

Usage :
    python retriever_init.py
"""

import json
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHROMA_DIR, DATA_FILE, get_embeddings

# Seuls les documents de plus de 2000 caractères sont découpés.
SPLIT_THRESHOLD = 2000
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)


def cheese_to_documents(fromage: dict) -> list[Document]:
    """Convertit une fiche fromage en Document LangChain (texte + métadonnées)."""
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

    # Bloc principal : caractéristiques structurées.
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

    # Sections textuelles disponibles.
    for field in ("texte_presentation", "texte_fabrication", "texte_historique", "texte_petit_truc"):
        text = (fromage.get(field) or "").strip()
        if text:
            title = field.replace("texte_", "").replace("_", " ").title()
            sections.append(f"{nom} - {title}:\n{text}")

    full_content = "\n\n".join(sections)
    return [Document(page_content=full_content, metadata={**base_metadata, "type": "full"})]


def build_documents(fromages: list[dict]) -> list[Document]:
    """Convertit toutes les fiches puis découpe les documents trop longs."""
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
        print(f"Suppression de la base existante : {CHROMA_DIR}")
        shutil.rmtree(CHROMA_DIR)

    print(f"Embedding de {len(chunks)} chunks...")
    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )
    print(f"Base vectorielle créée dans {CHROMA_DIR}")


if __name__ == "__main__":
    main()
