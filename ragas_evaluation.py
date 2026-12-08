"""Évalue la chaîne RAG (mode robuste) avec RAGAS sur un jeu de questions de référence.

Usage :
    python ragas_evaluation.py

Le juge est le LLM Ollama défini dans config.py. Les scores moyens sont affichés,
et les scores par question sont enregistrés dans ragas_results.csv.
"""

# Patch de compatibilité : ragas 0.2.x importe langchain_community.chat_models.vertexai,
# module supprimé des versions récentes de langchain-community. On fournit un stub
# (jamais utilisé ici) pour que l'import de ragas fonctionne.
import sys
from types import ModuleType

from langchain_core.language_models.chat_models import BaseChatModel


class _ChatVertexAIStub(BaseChatModel):
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        raise NotImplementedError

    @property
    def _llm_type(self):
        return "vertexai"


_m = ModuleType("langchain_community.chat_models.vertexai")
_m.ChatVertexAI = _ChatVertexAIStub
sys.modules["langchain_community.chat_models.vertexai"] = _m

from langchain_ollama import ChatOllama  # noqa: E402
from ragas import EvaluationDataset, evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import ContextPrecision, ContextRecall, Faithfulness, ResponseRelevancy  # noqa: E402
from ragas.run_config import RunConfig  # noqa: E402

from config import LLM_MODEL, get_embeddings  # noqa: E402
from llm import build_chain  # noqa: E402

OUTPUT_CSV = "ragas_results.csv"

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


def main() -> None:
    rag_chain = build_chain("robuste")

    # Génération des réponses avec notre pipeline (un seul retrieval par question).
    results = []
    for i, (question, reference) in enumerate(zip(questions, verite), start=1):
        print(f"Question {i}/{len(questions)} : {question}")
        output = rag_chain.invoke(question)
        print(f"Réponse : {output['answer']}\n")
        results.append({
            "user_input": question,
            "response": output["answer"],
            "retrieved_contexts": [doc.page_content for doc in output["docs"]],
            "reference": reference,
        })

    scores = evaluate(
        EvaluationDataset.from_list(results),
        metrics=[ContextPrecision(), ContextRecall(), Faithfulness(), ResponseRelevancy()],
        llm=LangchainLLMWrapper(ChatOllama(model=LLM_MODEL)),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
        run_config=RunConfig(timeout=300, max_workers=1),
    )

    print(scores)
    scores.to_pandas().to_csv(OUTPUT_CSV, index=False)
    print(f"Scores par question enregistrés dans {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
