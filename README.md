# 🧀 Cheese RAG Assistant

Assistant de questions-réponses sur les fromages français, basé sur un pipeline **RAG** (Retrieval-Augmented Generation) entièrement local : embeddings `BAAI/bge-m3`, base vectorielle **Chroma**, LLM `qwen2.5:7b` via **Ollama**, interface **Streamlit** et évaluation **RAGAS**.

Projet réalisé dans le cadre de l'UV AI31 (UTC).

## Données

- Source : fiches fromages du site [leguidedufromage.com](https://www.leguidedufromage.com).
- **736 fromages** (365 au lait de vache, 227 de chèvre, 109 de brebis…), structurés dans `fromages.json` : caractéristiques (lait, région, affinage, puissance, mois de dégustation, accords vins…) et textes (présentation, fabrication, historique, astuces).
- Après découpage : **2188 chunks** indexés dans `chroma_db/`. La base est fournie dans le repo, il n'est donc pas nécessaire de la reconstruire.

## Pipeline

```
extract_websites_html.py   parse_info_from_html.py   retriever_init.py            llm.py / app.py
 Scraping (Selenium)  ──►  Parsing HTML → JSON   ──►  Chunking + embeddings  ──►  Retrieval (k=10)
   fromages_html/            fromages.json             bge-m3 → chroma_db/          + prompt + qwen2.5:7b
```

1. **Scraping** : téléchargement des pages HTML des fiches fromages.
2. **Parsing** : extraction des champs utiles avec BeautifulSoup.
3. **Indexation** : un document par fromage (caractéristiques + textes). Les documents de plus de 2000 caractères sont découpés en chunks de 1000 caractères (chevauchement de 100).
4. **Génération** : les 10 chunks les plus proches sont injectés dans le prompt du LLM.

### Deux modes de prompt

| Mode | Comportement |
|---|---|
| **Robuste** (par défaut) | Réponses limitées au contexte, refus hors sujet, refus si l'information est absente, protection contre l'injection de prompt et la fuite d'instructions. |
| **Simple** | Prompt minimal, pour comparer les deux approches. |

## Structure du repo

| Fichier | Rôle |
|---|---|
| `config.py` | Configuration centrale : modèles, chemins, `k`, device |
| `extract_websites_html.py` | Scraping des pages HTML → `fromages_html/` |
| `parse_info_from_html.py` | Parsing HTML → `fromages.json` |
| `retriever_init.py` | Construction (ou reconstruction) de la base Chroma |
| `retriever_test.py` | Test du retriever seul, sans LLM |
| `llm.py` | Chaîne RAG (prompts simple et robuste) |
| `app.py` | Interface Streamlit |
| `ragas_evaluation.py` | Évaluation RAGAS sur 10 questions de référence |

## Installation

Prérequis : **Python 3.12** (les dépendances de `requirements.txt` sont figées pour cette version) et [Ollama](https://ollama.com/download).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen2.5:7b
```

Le modèle d'embeddings `BAAI/bge-m3` (~2 Go) est téléchargé automatiquement au premier lancement.

## Utilisation

```bash
# Interface web (http://localhost:8501)
streamlit run app.py

# En ligne de commande
python llm.py "Quels vins servir avec un Saint-Donatien ?"

# Tester uniquement le retriever
python retriever_test.py "Quelle est l'histoire du Rocamadour ?"
```

### Reconstruire les données (optionnel)

```bash
python extract_websites_html.py   # scraping (nécessite Chrome)
python parse_info_from_html.py    # → fromages.json
python retriever_init.py          # supprime puis reconstruit chroma_db/
```

## Configuration

Les réglages sont dans `config.py` et peuvent être modifiés par variables d'environnement :

| Variable | Défaut | Description |
|---|---|---|
| `RAG_LLM_MODEL` | `qwen2.5:7b` | Modèle Ollama |
| `RAG_EMBEDDING_MODEL` | `BAAI/bge-m3` | Modèle d'embeddings (reconstruire la base si vous le changez) |
| `RAG_DEVICE` | auto (`cuda` > `mps` > `cpu`) | Device des embeddings |
| `RAG_RETRIEVER_K` | `10` | Nombre de chunks récupérés |
| `RAG_CHROMA_DIR` | `./chroma_db` | Dossier de la base vectorielle |
| `RAG_DEBUG` | désactivé | `1` pour afficher le prompt complet envoyé au LLM |

Exemple : `RAG_LLM_MODEL=qwen3:8b streamlit run app.py`

## Évaluation

```bash
python ragas_evaluation.py
```

Le script évalue le mode robuste sur 10 questions avec réponses de référence. Les métriques sont : *Context Precision*, *Context Recall*, *Faithfulness* et *Response Relevancy*. Le juge est le même LLM Ollama. Les scores par question sont enregistrés dans `ragas_results.csv`.

## Dépannage

- **« Impossible de générer la réponse »** : vérifier qu'Ollama tourne (`ollama serve`) et que le modèle est installé (`ollama pull qwen2.5:7b`).
- **Erreur liée à `mps` ou `cuda`** : forcer le CPU avec `RAG_DEVICE=cpu`.
- **Réponses hors sujet ou vides** : vérifier que `chroma_db/` existe, ou le reconstruire avec `python retriever_init.py`.
