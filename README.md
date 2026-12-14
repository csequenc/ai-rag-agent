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

`evaluation/` contains the gold question dataset (`gold_dataset.json`), the evaluation runner (`evaluate.py`), a Groq-based answer judge (`judge.py`), and the most recently saved results (`results.json`).

From the repository root, run:

```bash
python -m evaluation.evaluate
```

The evaluator initializes the standalone RAG pipeline, compares retrieved source documents with the expected documents, asks the judge to assess generated answers, writes results to `evaluation/results.json`, and prints a summary.

The gold dataset currently contains **2 questions**. This is a smoke test, not a benchmark, and its results are not a reliable measure of overall quality.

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
