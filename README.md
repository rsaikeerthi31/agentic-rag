# Agentic RAG: Company Document Assistant

A question-answering agent for company documents, built with Python and LangGraph. A basic RAG pipeline searches once and answers from whatever comes back. This agent decides whether a search is needed, checks the results, and rewrites the query and searches again when something is missing. Answers list the document sections they came from.

![The app answering a question about maternity leave and pay, citing two documents](docs/screenshots/answer.png)

## Screenshots

The answer above combines two documents: the leave policy for the length of leave, and the benefits guide for pay. Each source opens to show the passage used, and "How I got this answer" lists the agent's steps.

When the documents don't cover a question, the agent rewrites the query and searches again. After three searches it says it found nothing instead of guessing:

![The agent searching three times for a pet policy, then saying it could not find one](docs/screenshots/not-found.png)

The start page, with the indexed documents in the sidebar:

![The start page with example questions and the document list](docs/screenshots/home.png)

The screenshots use the sample documents and `openai/gpt-oss-120b` on Groq.

## How it works

```mermaid
flowchart TD
    A[Analyze the question] -->|no documents needed| C[Reply directly]
    A -->|documents needed| R[Retrieve passages]
    R --> G[Grade relevance]
    G -->|enough to answer| W[Write answer with references]
    G -->|something missing| Q[Rewrite the query]
    Q --> R
    G -->|3 searches used, some passages found| W
    G -->|3 searches used, nothing found| N[Say it was not found]
```

| Step | What happens |
|---|---|
| Analyze | Labels the topic, resolves follow-ups such as "and for fathers?", and decides whether to search |
| Retrieve | Vector search over the document chunks, 4 per search |
| Grade | Keeps the relevant passages and names what is still missing |
| Rewrite | Writes a new query aimed at the missing part |
| Answer | Uses only the kept passages and cites them; says so if part of the question is not covered |

Relevant passages are carried over between searches, so one answer can combine several documents.

**Example:** "What is our maternity leave policy and how much will I be paid?" The leave policy gives the length of leave but refers to another document for pay. If the first search misses that document, the grader reports pay as missing and the agent searches for it.

## Setup

Requires Python 3.12 (the version it was tested with).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Put one API key in `.env`:

| Key | Model used | Get a key |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude (`claude-opus-5-5`) | https://platform.claude.com/settings/keys |
| `GROQ_API_KEY` | `openai/gpt-oss-120b` on Groq | https://console.groq.com/keys |

Groq does not host Claude models, so using Claude needs an Anthropic key. If both keys are set, Claude is used unless `LLM_PROVIDER=groq`.

## Run

```powershell
streamlit run app.py
```

Or from the terminal:

```powershell
python ask.py "What is our maternity leave policy?"
```

The first run downloads a small embedding model (about 80 MB). After that, embeddings are computed locally.

## Your own documents

Upload PDF, Markdown or text files in the sidebar, or put them in `data/documents` and restart the app. Changed files are re-indexed and deleted files are removed from the index. Scanned PDFs need OCR first.

The included documents describe a fictional company, Brightleaf Technologies.

**Privacy:** the index stays on your machine, but the question, recent chat and retrieved passages are sent to the LLM provider you chose.

## Project structure

```
app.py               Streamlit chat app
ask.py               Terminal version
rag/graph.py         The LangGraph workflow
rag/prompts.py       Prompts for each step
rag/llm.py           Claude and Groq behind one interface
rag/store.py         Chroma vector store and index sync
rag/documents.py     File reading and chunking
rag/config.py        Settings
data/documents/      Sample documents
tests/               Tests
docs/screenshots/    Screenshots for this README
```

## Tests

```powershell
pytest
```

The tests use a scripted LLM, so they need no API key. They cover the workflow's routes, citations, file reading and index updates. They do not measure the quality of a real model's answers.
