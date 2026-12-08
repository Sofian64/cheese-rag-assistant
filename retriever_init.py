import json
from langchain_core.documents import Document
from langchain_chroma import Chroma

#json
with open('fromages.json', 'r', encoding='utf-8') as f:
    fromages = json.load(f)

# conversion d'un fromage en documents pour Chroma (langchain)
def cheese_to_documents(fromage):
    nom = fromage['nom']
    carac = fromage['caracteristiques']

    # Métadonnées de base attachées à chaque chunk
    base_metadata = {
        "nom": nom,
        "lait": carac.get('lait', ''),
        "region": carac.get('region', ''),
        "departement": carac.get('departement', ''),
        "famille": carac.get('famille', ''),
        "puissance": str(carac.get('puissance', {}).get('note', '')),
        "fermier": carac.get('fermier', ''),
        "url": fromage.get('url', ''),
    }

    # Chunk principal : concatène les métadonnées et toutes les sections texte disponibles.
    metadata_text = f"""Fromage: {nom}
Lait: {carac.get('lait')} | Traitement: {carac.get('traitement')} | Famille: {carac.get('famille')} |
Région: {carac.get('region')} | Département: {carac.get('departement')} | Ville: {carac.get('ville')} |
Poids: {carac.get('poids')} | Affinage: {carac.get('affinage')} | Puissance: {carac.get('puissance', {}).get('note')}/7 - {carac.get('puissance', {}).get('label')} |
Fermier: {carac.get('fermier')} | Fromages similaires: {', '.join(carac.get('fromages_similaires', []))} |
Mois de dégustation: {', '.join(carac.get('mois_degustation', []))} | Forme: {carac.get('forme')} |
Recettes: {', '.join(carac.get('recettes', []))} |
Accords et accompagnements: {' | '.join([f"{a.get('type','')} - {a.get('appellation','')}" for a in carac.get('accompagnements', [])])}"""
    sections = [metadata_text]

    text_fields = ['texte_presentation', 'texte_fabrication', 'texte_historique', 'texte_petit_truc']
    for field in text_fields:
        text = (fromage.get(field) or '').strip()
        if text:
            title = field.replace('texte_', '').replace('_', ' ').title()
            sections.append(f"{nom} - {title}:\n{text}")

    full_content = "\n\n".join(sections)
    return [Document(page_content=full_content, metadata={**base_metadata, "type": "full"})]

all_docs = []

# print(cheese_to_documents(fromages[1]))

for fromage in fromages:
    all_docs.extend(cheese_to_documents(fromage))

print(f"Total documents: {len(all_docs)}")

#Chuncking (>2000 caractères) 
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

final_docs = []
for doc in all_docs:
    if len(doc.page_content) > 2000:
        splits = splitter.split_documents([doc])
        final_docs.extend(splits)
    else:
        final_docs.append(doc)

print(f"Total chunks after splitting: {len(final_docs)}")

# Init modele embeddings
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"} 
)

# enregistrement des embeddings dans la base Chroma 
print(f"Embedding {len(final_docs)} chunks locally...")
vectorstore = Chroma.from_documents(
    documents=final_docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)
