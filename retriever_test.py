from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# modele embedding
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"}
)

# chargement de la base chroma
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# retriever avec k=x documents retournés
retriever = vectorstore.as_retriever(search_kwargs={"k": 7})

# question sur le retriever
results = retriever.invoke("Quelle est l'histoire du fromage saint-donatien?")
for r in results:
    print(f"{r.metadata['nom']} — {r.page_content[:100]}...")