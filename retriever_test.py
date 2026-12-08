"""Teste le retriever seul (sans LLM) sur une question.

Usage :
    python retriever_test.py "Quelle est l'histoire du fromage saint-donatien ?"
"""

import sys

from langchain_chroma import Chroma

from config import CHROMA_DIR, get_embeddings

DEFAULT_QUESTION = "Quelle est l'histoire du fromage saint-donatien ?"


def main() -> None:
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=get_embeddings())
    retriever = vectorstore.as_retriever(search_kwargs={"k": 7})

    print(f"Question : {question}\n")
    for doc in retriever.invoke(question):
        print(f"{doc.metadata['nom']} — {doc.page_content[:100]}...")


if __name__ == "__main__":
    main()
