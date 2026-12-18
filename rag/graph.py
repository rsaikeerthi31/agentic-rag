"""The agent, as a LangGraph workflow.

analyze -> (no documents needed) -> chat -> END
        -> retrieve -> grade -> (enough)                     -> write_answer -> END
                             -> (not enough, searches left)  -> rewrite      -> retrieve
                             -> (no searches left, some found) -> write_answer -> END
                             -> (no searches left, none found) -> not_found    -> END
"""
import re
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from rag import config, prompts


class Analysis(BaseModel):
    needs_retrieval: bool
    topic: str
    question: str
    search_query: str


class Grade(BaseModel):
    relevant: list[int]
    sufficient: bool
    missing: str


class Rewrite(BaseModel):
    search_query: str


class Source(TypedDict):
    number: int
    source: str
    location: str
    text: str


class RAGState(TypedDict, total=False):
    # input
    message: str
    history: list[dict]          # earlier {"role", "content"} messages
    # working state
    needs_retrieval: bool
    topic: str
    question: str
    queries: list[str]           # every query tried, newest last
    candidates: list[Document]   # new chunks from the latest search
    seen: list[str]              # ids of every chunk already graded
    kept: list[Document]         # chunks judged relevant so far
    sufficient: bool
    missing: str
    # output
    answer: str
    sources: list[Source]


def label(doc: Document) -> str:
    location = doc.metadata["location"]
    return doc.metadata["source"] + (f" ({location})" if location else "")


def conversation(state: RAGState) -> str:
    recent = state.get("history", [])[-config.HISTORY_MESSAGES:]
    earlier = "\n".join(f"{m['role']}: {m['content']}" for m in recent) or "(none)"
    return f"Conversation so far:\n{earlier}\n\nLatest message:\n{state['message']}"


def number_citations(text: str, docs: list[Document]) -> tuple[str, list[Source]]:
    """Renumber citations in order of use and list only the passages that were cited.

    Citations that point to no passage are removed.
    """
    order: list[int] = []

    def replace(match: re.Match) -> str:
        out = ""
        for number in map(int, re.findall(r"\d+", match.group(1))):
            if 1 <= number <= len(docs):
                if number not in order:
                    order.append(number)
                out += f"[{order.index(number) + 1}]"
        return out

    text = re.sub(r"[\[【]\s*(\d+(?:\s*,\s*\d+)*)\s*[\]】]", replace, text)
    sources: list[Source] = [
        {"number": i, "source": docs[n - 1].metadata["source"],
         "location": docs[n - 1].metadata["location"], "text": docs[n - 1].page_content}
        for i, n in enumerate(order, 1)]
    return text, sources


def build_graph(llm, store):
    """`llm` needs decide() and write(); `store` needs search()."""

    def analyze(state: RAGState) -> RAGState:
        result = llm.decide(Analysis, prompts.ANALYZE, conversation(state))
        question = result.question.strip() or state["message"]
        return {"needs_retrieval": result.needs_retrieval, "topic": result.topic,
                "question": question, "queries": [result.search_query.strip() or question],
                "seen": [], "kept": []}

    def retrieve(state: RAGState) -> RAGState:
        found = store.search(state["queries"][-1])
        return {"candidates": [d for d in found if d.id not in state["seen"]]}

    def grade(state: RAGState) -> RAGState:
        kept, new = state["kept"], state["candidates"]
        if not new:  # the search only returned passages that were already graded
            return {"sufficient": False, "missing": state.get("missing") or state["question"]}
        passages = [f"[{i}] {'KEPT' if i <= len(kept) else 'NEW'} - {label(d)}\n{d.page_content}"
                    for i, d in enumerate(kept + new, 1)]
        result = llm.decide(Grade, prompts.GRADE, f"Question: {state['question']}\n\n"
                            "Passages:\n\n" + "\n\n".join(passages))
        kept = kept + [d for i, d in enumerate(new, len(kept) + 1) if i in result.relevant]
        return {"kept": kept, "seen": state["seen"] + [d.id for d in new],
                "sufficient": result.sufficient and bool(kept),
                "missing": result.missing.strip() or state["question"]}

    def rewrite(state: RAGState) -> RAGState:
        tried = "\n".join(f"- {q}" for q in state["queries"])
        result = llm.decide(Rewrite, prompts.REWRITE,
                            f"Question: {state['question']}\n\nMissing: {state['missing']}\n\n"
                            f"Queries already tried:\n{tried}")
        return {"queries": state["queries"] + [result.search_query.strip() or state["missing"]]}

    def write_answer(state: RAGState) -> RAGState:
        passages = "\n\n".join(f"[{i}] {label(d)}\n{d.page_content}"
                               for i, d in enumerate(state["kept"], 1))
        prompt = f"Passages:\n\n{passages}\n\nQuestion: {state['question']}"
        if not state["sufficient"]:
            prompt += f"\n\nThe search did not find everything. Possibly missing: {state['missing']}"
        text, sources = number_citations(llm.write(prompts.ANSWER, prompt), state["kept"])
        return {"answer": text, "sources": sources}

    def not_found(state: RAGState) -> RAGState:
        return {"answer": "I couldn't find anything about this in the documents, so I'd rather not "
                          "guess. Try rephrasing the question, or add a document that covers it.",
                "sources": []}

    def chat(state: RAGState) -> RAGState:
        return {"answer": llm.write(prompts.CHAT, conversation(state)), "sources": []}

    def after_grade(state: RAGState) -> str:
        if state["sufficient"]:
            return "write_answer"
        if len(state["queries"]) < config.MAX_SEARCHES:
            return "rewrite"
        return "write_answer" if state["kept"] else "not_found"

    graph = StateGraph(RAGState)
    for node in (analyze, retrieve, grade, rewrite, write_answer, not_found, chat):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "analyze")
    graph.add_conditional_edges(
        "analyze", lambda s: "retrieve" if s["needs_retrieval"] else "chat", ["retrieve", "chat"])
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["write_answer", "rewrite", "not_found"])
    graph.add_edge("rewrite", "retrieve")
    for last in ("write_answer", "not_found", "chat"):
        graph.add_edge(last, END)
    return graph.compile()


def describe_step(node: str, update: RAGState) -> str:
    """One line for the user about what a node just did."""
    if node == "analyze":
        return (f"Topic: {update['topic']}. Searching for “{update['queries'][-1]}”."
                if update["needs_retrieval"] else "No document search needed.")
    if node == "retrieve":
        names = sorted({d.metadata["source"] for d in update["candidates"]})
        count = len(update["candidates"])
        return (f"Found {count} new passage{'s' if count != 1 else ''} in {', '.join(names)}."
                if names else "The search returned no new passages.")
    if node == "grade":
        if update["sufficient"]:
            return f"Relevant passages so far: {len(update['kept'])}. That is enough to answer."
        return f"Not enough yet. Missing: {update['missing']}"
    if node == "rewrite":
        return f"Rewrote the query: “{update['queries'][-1]}”."
    if node == "not_found":
        return "Nothing relevant found after all searches."
    return "Wrote the answer."
