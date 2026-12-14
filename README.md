# AI RAG Agent: From First Principles to LangChain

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

The [24-case regression set](evaluation/gold_dataset.json) covers 8 AI questions, 8 climate questions, 4 requiring both documents and 4 with no supported answer. Each answerable case links to exact evidence spans. The loader verifies these against the indexed text files. The historical two-question report in `evaluation/results.json` predates this set.

```sh
python -m unittest evaluation.test_metrics test_chunker
python -m evaluation.evaluate
python -m evaluation.windows
```

These commands need only Python. The offline baseline ranks chunks by the sum of inverse document frequency weights for shared words. With five retrieved chunks and 20% overlap, the 20 answerable cases gave these macro averages.

| Characters | Source recall | Evidence recall | All evidence found | MRR@5 |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 97.5% | 51.7% | 45% | 0.384 |
| 200 | 100% | 78.3% | 70% | 0.742 |
| 400 | 97.5% | 92.5% | 90% | 0.875 |
| 800 | 100% | 95.0% | 90% | 0.883 |

Source recall measures expected filenames. Evidence recall requires a normalized quote inside a single chunk from the correct source. MRR uses the first matching chunk. Quotes split at boundaries can be missed. Larger windows also send more text, so this comparison does not hold context cost fixed. Treat these as development results on two files.

## Live evaluation

Run `python -m evaluation.evaluate --mode live` with dependencies installed and `GROQ_API_KEY` set. This uses the standalone dense retriever, reranker and generator. It sends data to Groq and can incur usage costs. The four unsupported questions use exact abstention after case and whitespace normalization. The other 20 receive model judgments. Invalid judgments are reported separately and cause a nonzero exit after the report is saved. A model judge can share generator biases.

Inspect `evaluation/offline_results.json` or `evaluation/live_results.json` for category breakdowns and individual ranks. Null means unmeasured.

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
