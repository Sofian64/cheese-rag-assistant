# 🧀 Cheese RAG Assistant

A question-answering assistant about French cheeses, built on a fully local **RAG** (Retrieval-Augmented Generation) pipeline: `BAAI/bge-m3` embeddings, a **Chroma** vector store, the `qwen2.5:7b` LLM served by **Ollama**, a **Streamlit** interface and a **RAGAS** evaluation.

Built as part of the AI31 course (Information Retrieval) at the Université de Technologie de Compiègne (UTC), France.

## Data

- Source: the cheese records of [leguidedufromage.com](https://www.leguidedufromage.com), a French website.
- **736 cheeses** (365 cow's milk, 227 goat's milk, 109 sheep's milk…), structured in `fromages.json`: characteristics (milk, region, ageing, strength, best months, wine pairings…) and texts (presentation, production, history, tips).
- After splitting: **2,188 chunks** indexed in `chroma_db/`. The store ships with the repo, so there is no need to rebuild it.
- The corpus is in **French**, and so are the JSON keys (`nom`, `lait`, `region`…), which mirror the source website.

## Pipeline

```
extract_websites_html.py   parse_info_from_html.py   retriever_init.py              llm.py / app.py
 Scraping (Selenium)  ──►  HTML parsing → JSON   ──►  Chunking + embeddings  ──►  Retrieval (k=10)
   fromages_html/            fromages.json             bge-m3 → chroma_db/          + prompt + qwen2.5:7b
```

1. **Scraping**: downloads the HTML page of every cheese.
2. **Parsing**: extracts the relevant fields with BeautifulSoup.
3. **Indexing**: one document per cheese (characteristics + texts). Documents longer than 2,000 characters are split into 1,000-character chunks (100-character overlap).
4. **Generation**: the 10 closest chunks are injected into the LLM prompt.

### Two prompt modes

| Mode | Behaviour |
|---|---|
| **Robust** (default) | Answers grounded in the context only, refuses off-topic questions, says so when the information is missing, resists prompt injection and instruction leaks. |
| **Simple** | Minimal prompt with no safeguards: it answers in any language, does not refuse off-topic questions and is not protected against prompt injection. Used as a baseline to show what the robust prompt adds. |

### Languages

The corpus is in French, but the assistant can be questioned in **French or English**. `bge-m3` is a multilingual embedding model, so a question in English still retrieves the right French documents.

**Which language does the assistant answer in?**

| Question language | Robust mode | Simple mode |
|---|---|---|
| French | French | French |
| English | **French** | English |
| Any other language | **French** | Usually the language of the question |

- **The robust mode always answers in French.** Its prompt is written in French, like the corpus, and it is the version the project was tested and evaluated with (see [Evaluation](#evaluation)). Its refusal messages are in French as well.
- **The simple mode answers in the language of the question.** It has no safeguards and serves as a baseline.

> **Best results in French.** The whole corpus comes from French web pages, so French questions match the documents most closely. English questions work well for questions about a specific cheese. Open questions using technical vocabulary (e.g. "blue-veined" for *pâte persillée*) can retrieve slightly less precise documents.

> **Why not bilingual answers in robust mode?** We tried a version of the robust prompt that answered in French or English depending on the question. With a small local model like `qwen2.5:7b`, it was not reliable: it sometimes mixed both languages in a single answer. We kept the French-only prompt, which behaves consistently.

## Repository structure

| File | Purpose |
|---|---|
| `config.py` | Central configuration: models, paths, `k`, device |
| `extract_websites_html.py` | Scraping of the HTML pages → `fromages_html/` |
| `parse_info_from_html.py` | HTML parsing → `fromages.json` |
| `retriever_init.py` | Builds (or rebuilds) the Chroma store |
| `retriever_test.py` | Tests the retriever alone, without the LLM |
| `llm.py` | RAG chain (simple and robust prompts) |
| `app.py` | Streamlit interface |
| `ragas_evaluation.py` | RAGAS evaluation on 10 reference questions |

## Installation

Requirements: **Python 3.12** (the versions in `requirements.txt` are pinned for it) and [Ollama](https://ollama.com/download).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen2.5:7b
```

The `BAAI/bge-m3` embedding model (~2 GB) is downloaded automatically on first run.

## Usage

```bash
# Web interface (http://localhost:8501)
streamlit run app.py

# Command line
python llm.py "Which wines go well with a Saint-Donatien?"

# Retriever only
python retriever_test.py "What is the history of Rocamadour?"
```

### Rebuilding the data (optional)

```bash
python extract_websites_html.py   # scraping (requires Google Chrome)
python parse_info_from_html.py    # → fromages.json
python retriever_init.py          # deletes and rebuilds chroma_db/
```

## Configuration

Settings live in `config.py` and can be overridden with environment variables:

| Variable | Default | Description |
|---|---|---|
| `RAG_LLM_MODEL` | `qwen2.5:7b` | Ollama model |
| `RAG_EMBEDDING_MODEL` | `BAAI/bge-m3` | Embedding model (rebuild the store if you change it) |
| `RAG_DEVICE` | auto (`cuda` > `mps` > `cpu`) | Embedding device |
| `RAG_RETRIEVER_K` | `10` | Number of retrieved chunks |
| `RAG_CHROMA_DIR` | `./chroma_db` | Vector store folder |
| `RAG_DEBUG` | off | Set to `1` to print the full prompt sent to the LLM |

Example: `RAG_LLM_MODEL=qwen3:8b streamlit run app.py`

## Evaluation

```bash
python ragas_evaluation.py
```

The script evaluates the robust mode on 10 questions with reference answers. The test set is in French, like the corpus. The metrics are *Context Precision*, *Context Recall*, *Faithfulness* and *Response Relevancy*, and the judge is the same Ollama LLM. Per-question scores are saved to `ragas_results.csv`.

## Troubleshooting

- **"Could not generate an answer"**: make sure Ollama is running (`ollama serve`) and the model is installed (`ollama pull qwen2.5:7b`).
- **`mps` or `cuda` error**: force the CPU with `RAG_DEVICE=cpu`.
- **Empty or off-topic answers**: check that `chroma_db/` exists, or rebuild it with `python retriever_init.py`.
