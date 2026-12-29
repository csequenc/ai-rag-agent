# AI RAG Agent and retrieval evaluation

This repository combines a FastAPI tool-calling agent with standalone retrieval experiments. On [30 Python API questions](evaluation/stdlib_snapshot.json), word TF-IDF and reranked LSA both retrieved the correct API in the top five 28 times. Median lookup took 0.46 ms for TF-IDF and 1.68 ms for reranked LSA. Plain LSA produced the most correct first results (23/30). These timings cover offline retrieval only.

The `/query` endpoint currently returns an empty `sources` list and logs raw questions and answers locally. Use non-sensitive test data.

A learning project built in two stages:

- **Manual implementation** on the `manual-implementation` branch explores agent planning, tool dispatch, and RAG from first principles.
- **LangChain implementation** on `main` uses LangChain `create_agent` for agent orchestration and tool calling.

The two branches are learning stages; `main` contains the LangChain implementation.

---

# Features

## LangChain Agent on `main`

- LangChain `@tool` and `create_agent`
- Calculator, weather, and RAG search tools
- FAISS-backed document retrieval

## Standalone RAG and Evaluation Pipeline

- Document chunking with overlap
- Sentence Transformer embeddings
- FAISS vector search
- Cross-Encoder reranking
- Groq-based answer generation

---

# Repository Branches

## `manual-implementation`

Implements the agent components manually, including planning, tool selection, and dispatch.

## `main`

Uses LangChain for agent orchestration and tool calling.

---

# Project Structure

```
ai-rag-agent/
├── main.py
├── api.py
├── framework_tools.py
├── framework_rag.py
├── chunker.py
├── retriever.py
├── reranker.py
├── generator.py
├── rag.py
├── utils.py
├── test_tool_call.py
├── data/
├── evaluation/
│   ├── evaluate.py
│   ├── gold_dataset.json
│   ├── judge.py
│   └── results.json
├── logs/
│   └── .gitkeep
├── requirements.txt
└── README.md
```

`logs/requests.jsonl` is runtime output and is not tracked by Git.

---

# Installation

Clone the repository:

```bash
git clone https://github.com/csequenc/ai-rag-agent.git
cd ai-rag-agent
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file. `GROQ_API_KEY` is needed for Groq-powered generation and evaluation. `OPENWEATHER_API_KEY` is needed for the weather tool.

```env
GROQ_API_KEY=your_groq_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
```

---

# Run

Run the command-line agent:

```bash
python main.py
```

Start the FastAPI server from the repository root:

```bash
uvicorn api:app --reload
```

The API exposes `POST /query`. Send JSON such as:

```json
{"query": "What is climate change?"}
```

The response includes an `answer` and a `sources` field, which is currently an empty list. Requests are appended to `logs/requests.jsonl`, including the query and answer. Treat these runtime logs as potentially sensitive user data.

---

# Evaluation

The [60-case regression set](evaluation/gold_dataset.json) includes 8 AI, 8 climate, 24 operations, 12 cross-document and 8 unsupported questions. The two original notes are joined by eight fictional Atlas and Boreal store and library policies. Similar names, deadlines and procedures create competing answers. The loader checks annotated spans against the ten indexed `.txt` files. The historical two-case `results.json` predates this set.

## Run offline

```sh
python -m unittest evaluation.test_metrics evaluation.test_stages test_chunker
python -m evaluation.evaluate
python -m evaluation.windows
python -m pip install -r evaluation/requirements.txt
python -m evaluation.stages
```

The first three commands require only Python. The window sweep ranks passages by IDF-weighted word overlap with 20% character overlap between chunks. The stage comparison fits 64-dimensional latent semantic analysis (LSA) on the corpus, then reranks the top 20 candidates by character TF-IDF cosine similarity. Each method returns five passages.

| Offline method | Characters | Source recall | Evidence recall | All spans found | MRR@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word overlap | 100 | 95.2% | 67.9% | 33/52 | 0.537 |
| Word overlap | 200 | 97.1% | 84.9% | 42/52 | 0.766 |
| Word overlap | 400 | 95.2% | 93.3% | 48/52 | 0.859 |
| Word overlap | 800 | 97.1% | 95.2% | 48/52 | 0.868 |
| LSA | 400 | 98.1% | 98.1% | 50/52 | 0.875 |
| LSA + character reranking | 400 | 100% | 100% | 52/52 | 0.934 |

These are macro averages over 52 answerable development questions. Source recall checks filenames. Evidence recall checks annotated quotes inside individual passages from the right source. MRR uses the first evidence hit. Reranking recovered missing spans for rag-19 and rag-20. The synthetic policies are short and often fit inside a single chunk. These results measure retrieval on this fixture only. A quoted fragment can be insufficient to answer a question, and split quotes can be missed. Wider windows also increase the context budget.

## Held-out Python documentation lookup

[30 questions](evaluation/stdlib_questions.json) ask for fully qualified Python API names. They were written separately from the 60 development cases before running these comparisons. The index contains one public callable per document from collections, functools, itertools, math, shutil and statistics, using the installed interpreter's documentation. No reference answers enter the search index. The fixed question set is public now. Treat future tuning on these cases as development work.

```sh
python -m pip install -r evaluation/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m evaluation.stdlib
python -m unittest evaluation.test_stdlib evaluation.test_stages evaluation.test_metrics test_chunker
```

[Recorded run](evaluation/stdlib_snapshot.json) on CPython 3.12.16 and scikit-learn 1.8.0 with 141 documents. Local runs write `evaluation/stdlib_results.json`. The hash covers the documents and questions. Python versions may change the corpus.

| Method | Exact first answer | Hit@5 | MRR@5 | Median lookup | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word TF-IDF | 22/30 | 28/30 | 0.806 | 0.46 ms | 1.52 ms |
| LSA | 23/30 | 26/30 | 0.808 | 0.71 ms | 1.57 ms |
| LSA + character reranking | 22/30 | 28/30 | 0.818 | 1.68 ms | 3.12 ms |

Each method returns the top symbol as its answer. Reranking helped two first answers and hurt three. For example, it promoted `itertools.zip_longest` from second to first but demoted `shutil.which` to second. A one-question margin is too small to claim superiority.

Latency includes query transformation and ranking across five shuffled passes after a warm-up, excluding index construction. All methods made zero API calls ($0 provider fees). Local compute was not priced. This measures exact API selection, not generated prose, neural model latency or live provider cost.

## Evaluate the neural pipeline

Install the root requirements first. Run these commands separately from the repository root.

| Command | What it isolates |
| --- | --- |
| `python -m evaluation.stages --engine neural` | MiniLM and FAISS top five versus BGE reranking of 20 candidates. Requires model weights only |
| `python -m evaluation.evaluate --mode oracle` | Generation with source excerpts selected by annotated spans, or empty context for unsupported questions |
| `python -m evaluation.evaluate --mode live` | End-to-end standalone RAG using 400-character windows and 80-character overlap |

Oracle and live runs require `GROQ_API_KEY` and send text to Groq. Each full run can use 60 generation and 52 judge calls. Compare case IDs across reports to investigate failures. Oracle contexts use normalized excerpts around the first occurrence of each quote. The reference answer goes to the judge only. The eight unsupported cases use exact abstention after case and whitespace normalization. The judge can share generator biases. Missing judgments are counted separately and trigger a nonzero exit after saving.

Reports are written to `evaluation/<mode>_results.json` or `evaluation/<engine>_results.json` with per-case and category details. Null means unmeasured. Subsequent runs replace the report for that mode.

## Prompt-injection handling

The standalone RAG generation prompt in `generator.py` tells the model to treat retrieved text as reference material and not follow instructions in it. This is a prompt instruction, not a general prompt-injection defense. The LangChain path on `main` does not use this prompt for its retrieved context.

---

# Example Queries

```
25 * 17
```

```
What is climate change?
```

```
What is the weather in Delhi?
```

```
Summarize the causes of global warming.
```

---

# Learning Outcomes

Concepts explored in this learning project include:

- Retrieval-Augmented Generation (RAG)
- Semantic search and vector embeddings
- FAISS indexing
- Cross-Encoder reranking in the standalone RAG pipeline
- Tool calling and tool dispatch
- Planner design
- LangChain tools and `create_agent`
- External API integration
- Modular AI agent design

---

# Future Improvements

- Persistent FAISS index
- Streaming responses
- Conversation memory
- Multi-tool reasoning
- LangGraph workflows
- MCP integration
- Multi-agent architecture

## Checking document boundaries

Run `python -m unittest test_chunker` without a model or API key. The default window is 400 characters with an 80-character overlap. A tail shorter than half a window stays with its neighbour, so the final chunk can exceed 400 characters. Rebuild the index after changing these settings.
