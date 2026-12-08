# Compatibility patch: langchain-community 0.3+ removed chat_models.vertexai
import sys
from types import ModuleType
from langchain_core.language_models.chat_models import BaseChatModel


class _ChatVertexAIStub(BaseChatModel):
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        raise NotImplementedError
    async def _agenerate(self, messages, stop=None, run_manager=None, **kw):
        raise NotImplementedError
    @property
    def _llm_type(self): return "vertexai"

_m = ModuleType("langchain_community.chat_models.vertexai")
_m.ChatVertexAI = _ChatVertexAIStub
sys.modules["langchain_community.chat_models.vertexai"] = _m

from ragas.run_config import RunConfig
from openai import OpenAI
from ragas.llms import LangchainLLMWrapper
from langchain_ollama import ChatOllama
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.metrics import ContextPrecision, ContextRecall, Faithfulness, ResponseRelevancy
from llm import rag_chain, retriever

# Config LLM et embeddings pour RAGAS
client = OpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/v1"
)
ragas_llm = LangchainLLMWrapper(ChatOllama(model="qwen2.5:7b"))
ragas_embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="BAAI/bge-m3", model_kwargs={"device": "cpu"})
)
# dataset de test questions avec réponses
questions = [
    "Quelle organisation a repris la production fromagère de l'Abbaye de Belloc en 2021 ?",
    "Quels arômes développe l'Abbaye de Belloc avec l'affinage ?",
    "Comment est fabriqué le Camembert au Calvados ?",
    "Quelle est la période de dégustation optimale du Camembert au Calvados ?",
    "Quels sont les accords vins recommandés pour le Saint-Donatien ?",
    "Quels sont les mois de dégustation optimale du Saint-Donatien ?",
    "Quelle est la durée minimale d'affinage de l'Ossau-Iraty selon son format ?",
    "De quelles races de brebis provient le lait utilisé pour l'Ossau-Iraty ?",
    "Quelle est la durée minimale d'affinage du Rocamadour ?",
    "Comment s'appelait le Rocamadour autrefois ?",
]

verite = [
    "C'est l'organisation Habitat et Humanisme qui a repris la production en juin 2021.",
    "Avec l'affinage, l'Abbaye de Belloc développe des arômes de fruits grillés et de caramel.",
    "Le Camembert au Calvados est produit à partir d'un Camembert du pays d'Auge plongé 3 à 4 heures dans du Calvados, puis recouvert de chapelure pour fixer les arômes.",
    "La période de dégustation optimale du Camembert au Calvados s'étale de mai à août, mais il est excellent de mars à novembre.",
    "Les accords recommandés pour le Saint-Donatien sont : Blanc AOP Coteaux du Giennois, Blanc AOP Mercurey, Rouge AOP Sancerre et Rouge Santenay Premier Cru.",
    "Le Saint-Donatien se déguste de mars à novembre.",
    "La durée minimale d'affinage est de 120 jours pour les fromages de 4 à 7 kg, et de 80 jours pour les fromages de 2 à 3 kg.",
    "Le lait de l'Ossau-Iraty provient de brebis de races basco-béarnaise, manech tête noire ou manech tête rousse.",
    "La durée minimale d'affinage du Rocamadour est de 6 jours à partir du jour de démoulage.",
    "Le Rocamadour s'appelait autrefois Fromage de Rocamadour ou Cabécou de Rocamadour.",
]

# On génère les réponses en utilisant notre pipeline rag
results = []
for i, question in enumerate(questions):
    print(f"Question {i+1}/{len(questions)} : {question}")
    contexts = retriever.invoke(question)
    answer = rag_chain.invoke(question)
    answer = rag_chain.invoke(question)
    print(f"Réponse : {answer}")
    results.append({
        "user_input": question,
        "response": answer,
        "retrieved_contexts": [doc.page_content for doc in contexts],
        "reference": verite[i]
    })

# dataset ragas
dataset = EvaluationDataset.from_list(results)

# methode evaluate de ragas (fait tous les tests et calculs métriques)
scores = evaluate(
    dataset,
    metrics=[
        ContextPrecision(),
        ContextRecall(),
        Faithfulness(),
        ResponseRelevancy(),
    ],
    llm=ragas_llm,
    embeddings=ragas_embeddings,
    run_config=RunConfig(timeout=300, max_workers=1)
)

print(scores)