# AI31 Projet RAG

Ce projet met en place un pipeline RAG (Retrieval-Augmented Generation) autour d'une base Chroma locale et d'un modèle Ollama, avec une interface Streamlit.

## Prérequis

- Python 3.10+ (recommandé)
- Un environnement virtuel Python
- Ollama installé localement

## 1) Installer les dépendances Python

Depuis la racine du projet :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Installer Ollama

Installer Ollama depuis le site officiel :

- https://ollama.com/download

Une fois installé, vérifier qu'il est disponible :

```bash
ollama --version
```

## 3) Télécharger le modèle LLM souhaité

Exemple avec le modèle utilisé dans `llm.py` :

```bash
ollama pull qwen2.5:7b
```

Vous pouvez remplacer par un autre modèle Ollama, puis adapter la ligne correspondante dans `llm.py`.

## 4) Configurer le retriever : `mps` ou `cpu`

Dans `llm.py` et `retriever_init.py`, section `HuggingFaceEmbeddings`, ajuster :

```python
model_kwargs={"device": "mps"}
```

- Utiliser `mps` sur Mac Apple Silicon (M1/M2/M3).
- Utiliser `cpu` si `mps` n'est pas disponible.

Exemple CPU :

```python
model_kwargs={"device": "cpu"}
```

## 5) Préparer la base vectorielle (si nécessaire)

Le projet attend un dossier `./chroma_db` déjà initialisé.

Si ce n'est pas encore fait :

```bash
python retriever_init.py
```

> **Base vectorielle actuelle :** 736 documents → 2188 chunks après découpage.

## 6) Lancer l'application Streamlit

```bash
streamlit run app.py
```

L'interface s'ouvre automatiquement dans le navigateur (par défaut sur `http://localhost:8501`).

## 7) Lancer le script en ligne de commande (optionnel)

```bash
python llm.py
```

Le script enverra une question exemple et affichera :

- le prompt final (debug)
- la réponse générée par le modèle

## Dépannage rapide

- Erreur Ollama non trouvé : vérifier l'installation et que la commande `ollama` est dans le PATH.
- Erreur sur le modèle : relancer `ollama pull <nom_du_modele>`.
- Erreur liée à `mps` : passer `device` à `cpu` dans `llm.py` et `retriever_init.py`.
- Réponse vide/hors sujet : vérifier que `chroma_db` contient bien les embeddings attendus.
- Erreur Streamlit : vérifier que `streamlit` est bien installé (`pip install streamlit`).
