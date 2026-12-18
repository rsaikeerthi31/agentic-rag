"""Streamlit chat app: streamlit run app.py"""
import logging
from pathlib import Path

import streamlit as st

from rag import config
from rag.documents import SUPPORTED
from rag.graph import build_graph, describe_step
from rag.llm import LLM, LLMError, fingerprint
from rag.store import VectorStore


class HideClosedTabErrors(logging.Filter):
    """On Windows, closing a browser tab logs a harmless ConnectionResetError traceback."""

    def filter(self, record):
        error = record.exc_info[1] if record.exc_info else None
        return not isinstance(error, ConnectionResetError)


logging.getLogger("asyncio").addFilter(HideClosedTabErrors())

EXAMPLES = [
    "What is our maternity leave policy?",
    "How much will I be paid during maternity leave?",
    "Can I work from another country for a month?",
]

st.set_page_config(page_title="Company Document Assistant", page_icon="📄")


@st.cache_resource(show_spinner="Indexing documents (the first run downloads a small embedding model)...")
def get_store():
    store = VectorStore()
    return store, store.sync()


@st.cache_resource(max_entries=1)
def get_graph(settings: str):
    """Built once per provider, model and key; `settings` changes when .env does."""
    llm = LLM()
    return build_graph(llm, get_store()[0]), f"{llm.provider}: {llm.model}"


def escape(text: str) -> str:
    return text.replace("$", r"\$")  # Streamlit would read $...$ as a formula


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(escape(message["content"]))
        if message.get("sources"):
            st.caption("Sources")
            for s in message["sources"]:
                place = f" · {s['location']}" if s["location"] else ""
                with st.expander(f"[{s['number']}] {s['source']}{place}"):
                    st.text(s["text"])
        if message.get("steps"):
            with st.expander("How I got this answer"):
                for step in message["steps"]:
                    st.markdown(f"- {escape(step)}")


def show_errors(result) -> None:
    for name, error in result.errors.items():
        st.warning(f"Skipped {name}: {error}")


store, first_sync = get_store()

with st.sidebar:
    st.header("Documents")
    with st.form("upload", clear_on_submit=True, border=False):
        uploads = st.file_uploader("Add PDF, Markdown or text files", accept_multiple_files=True,
                                   type=[s.lstrip(".") for s in sorted(SUPPORTED)])
        submitted = st.form_submit_button("Add and update index")
    if submitted:
        for upload in uploads:
            (config.DOCUMENTS_DIR / Path(upload.name).name).write_bytes(upload.getvalue())
        with st.spinner("Indexing..."):
            result = store.sync()
        show_errors(result)
        st.success(f"{len(result.indexed)} indexed, {len(result.removed)} removed.")
    else:
        show_errors(first_sync)
    indexed = store.sources()
    for name, count in indexed.items():
        st.markdown(f"- {name} ({count} chunk{'s' if count != 1 else ''})")
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("Company Document Assistant")

try:
    graph, model_name = get_graph(fingerprint())
except LLMError as exc:
    st.error(str(exc))
    st.button("I've saved the key, try again")
    st.stop()
st.caption(f"Answers come from your documents, with references. Model: {model_name}")

if not indexed:
    st.info("Add a document in the sidebar to get started.")
    st.stop()

messages = st.session_state.setdefault("messages", [])
for message in messages:
    show_message(message)

question = st.chat_input("Ask about a policy or procedure")
if not messages and not question:
    for example in EXAMPLES:
        if st.button(example):
            question = example

if question:
    history = [{"role": m["role"], "content": m["content"]} for m in messages]
    with st.chat_message("user"):
        st.markdown(escape(question))
    final, steps = {}, []
    try:
        with st.status("Working on it...") as status:
            for step in graph.stream({"message": question, "history": history},
                                     stream_mode="updates"):
                for node, update in step.items():
                    steps.append(describe_step(node, update))
                    status.update(label=escape(steps[-1]))
                    st.markdown(f"- {escape(steps[-1])}")
                    final.update(update)
    except LLMError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # show anything unexpected on the page instead of a traceback
        logging.exception("Question failed")
        st.error(f"Something went wrong: {exc}. Please try again.")
        st.stop()
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": final["answer"],
                     "sources": final["sources"], "steps": steps})
    st.rerun()
