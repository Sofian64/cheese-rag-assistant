"""Configuration centrale du projet (modifiable via variables d'environnement)."""

import os

CHROMA_DIR = os.getenv("RAG_CHROMA_DIR", "./chroma_db")
DATA_FILE = os.getenv("RAG_DATA_FILE", "fromages.json")

EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-m3")
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "qwen2.5:7b")
RETRIEVER_K = int(os.getenv("RAG_RETRIEVER_K", "10"))


def get_device() -> str:
    """Device des embeddings : RAG_DEVICE si défini, sinon cuda > mps > cpu."""
    forced = os.getenv("RAG_DEVICE")
    if forced:
        return forced
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_embeddings():
    """Modèle d'embeddings partagé par l'indexation, le retriever et l'évaluation."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": get_device()},
    )
