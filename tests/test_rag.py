"""These tests use a scripted LLM, so they need no API key."""
from types import SimpleNamespace

import numpy as np
import pytest
from chromadb import EmbeddingFunction
from langchain_core.documents import Document

from rag import config
from rag.documents import load_chunks
from rag.graph import Analysis, Grade, Rewrite, build_graph, number_citations
from rag import llm as llm_module
from rag.llm import LLM, LLMError, choose_provider, fingerprint
from rag.store import VectorStore


class WordCountEmbedding(EmbeddingFunction):
    """Enough to check storage without downloading a model."""

    def __init__(self):
        pass

    def __call__(self, input):
        words = ["leave", "laptop", "hotel"]
        return [np.array([t.count(w) + 0.01 for w in words], dtype=np.float32) for t in input]


class FakeLLM:
    def __init__(self, decisions, text="Answer [1]."):
        self.decisions, self.text, self.prompts = list(decisions), text, []

    def decide(self, schema, system, user):
        self.prompts.append(user)
        decision = self.decisions.pop(0)
        assert isinstance(decision, schema), f"expected {schema.__name__}, got {decision!r}"
        return decision

    def write(self, system, user):
        self.prompts.append(user)
        return self.text


class FakeStore:
    def __init__(self, results):
        self.results, self.queries = results, []

    def search(self, query):
        self.queries.append(query)
        return self.results.get(query, [])


def doc(id_, source="a.md"):
    return Document(id=id_, page_content=f"text {id_}", metadata={"source": source, "location": "S"})


def analysis(query, needs=True):
    return Analysis(needs_retrieval=needs, topic="HR policy", question="full question",
                    search_query=query)


def run(llm, store):
    return build_graph(llm, store).invoke({"message": "q"})


def test_answers_after_one_search():
    store = FakeStore({"q1": [doc("a"), doc("b", "b.md")]})
    out = run(FakeLLM([analysis("q1"), Grade(relevant=[2], sufficient=True, missing="")]), store)
    assert store.queries == ["q1"]
    assert [s["source"] for s in out["sources"]] == ["b.md"]


def test_small_talk_skips_the_search():
    store = FakeStore({})
    out = run(FakeLLM([analysis("", needs=False)], "Hello!"), store)
    assert out["answer"] == "Hello!" and store.queries == [] and out["sources"] == []


def test_rewrites_query_and_combines_both_searches():
    store = FakeStore({"q1": [doc("a")], "q2": [doc("a"), doc("b", "b.md")]})
    llm = FakeLLM([analysis("q1"), Grade(relevant=[1], sufficient=False, missing="pay"),
                   Rewrite(search_query="q2"), Grade(relevant=[2], sufficient=True, missing="")],
                  "Both [1][2].")
    out = run(llm, store)
    assert store.queries == ["q1", "q2"]
    assert [s["source"] for s in out["sources"]] == ["a.md", "b.md"]
    assert "Missing: pay" in llm.prompts[2]


def test_gives_up_without_guessing():
    store = FakeStore({"q1": [doc("a")], "q2": [doc("b")], "q3": [doc("c")]})
    bad = Grade(relevant=[], sufficient=False, missing="x")
    out = run(FakeLLM([analysis("q1"), bad, Rewrite(search_query="q2"), bad,
                       Rewrite(search_query="q3"), bad]), store)
    assert len(store.queries) == config.MAX_SEARCHES
    assert "couldn't find" in out["answer"] and out["sources"] == []


def test_partial_answer_is_told_what_is_missing():
    store = FakeStore({"q1": [doc("a")]})  # later searches return nothing new
    llm = FakeLLM([analysis("q1"), Grade(relevant=[1], sufficient=False, missing="the fee"),
                   Rewrite(search_query="q2"), Rewrite(search_query="q3")])
    out = run(llm, store)
    assert "Possibly missing: the fee" in llm.prompts[-1]
    assert len(out["sources"]) == 1


def test_sufficient_without_any_passage_is_not_trusted():
    store = FakeStore({"q1": [doc("a")]})
    llm = FakeLLM([analysis("q1"), Grade(relevant=[], sufficient=True, missing=""),
                   Rewrite(search_query="q2"), Rewrite(search_query="q3")])
    assert "couldn't find" in run(llm, store)["answer"]


def test_citations_are_renumbered_and_invalid_ones_removed():
    text, sources = number_citations("A [3]. B [1, 3]. C [9]. D 【1】.",
                                     [doc("a"), doc("b"), doc("c")])
    assert text == "A [1]. B [2][1]. C . D [2]."
    assert [s["text"] for s in sources] == ["text c", "text a"]


def test_markdown_chunks_carry_their_section():
    chunk = load_chunks("p.md", b"# Leave\n\n## Maternity\n\n26 weeks.")[0]
    assert chunk.metadata == {"source": "p.md", "location": "Leave > Maternity"}
    assert "Maternity" in chunk.page_content and "26 weeks" in chunk.page_content


def make_pdf(*pages: str) -> bytes:
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET"
        objects.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    return out.encode()


def test_pdf_chunks_carry_their_page():
    chunks = load_chunks("p.pdf", make_pdf("First page", "Second page"))
    assert [(c.metadata["location"], c.page_content) for c in chunks] == [
        ("page 1", "First page"), ("page 2", "Second page")]


def test_sync_adds_updates_removes_and_reports_errors(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.txt").write_text("leave leave")
    (docs / "it.txt").write_text("laptop")
    (docs / "broken.pdf").write_bytes(b"not a pdf")
    store = VectorStore(tmp_path / "db", WordCountEmbedding())

    first = store.sync(docs)
    assert first.indexed == ["it.txt", "leave.txt"] and list(first.errors) == ["broken.pdf"]
    assert store.search("laptop", 1)[0].metadata["source"] == "it.txt"
    assert store.sync(docs).indexed == []

    (docs / "leave.txt").write_text("hotel")
    (docs / "it.txt").unlink()
    second = store.sync(docs)
    assert second.indexed == ["leave.txt"] and second.removed == ["it.txt"]
    assert [d.page_content for d in store.search("hotel", 5)] == ["hotel"]


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    """A private .env for the test; the real one and the shell's variables are ignored."""
    path = tmp_path / ".env"
    monkeypatch.setattr(llm_module, "ENV_FILE", path)
    for key in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "LLM_PROVIDER", "GROQ_MODEL"):
        monkeypatch.delenv(key, raising=False)
    return path


@pytest.mark.parametrize("text, expected", [
    ("ANTHROPIC_API_KEY=sk-ant-1\nGROQ_API_KEY=gsk_1", "claude"),
    ("GROQ_API_KEY=gsk_1", "groq"),
    ("ANTHROPIC_API_KEY=sk-ant-1\nGROQ_API_KEY=gsk_1\nLLM_PROVIDER=Groq", "groq"),
    ("ANTHROPIC_API_KEY=your_key_here\nGROQ_API_KEY= gsk_1 ", "groq"),
    ("GROQ_API_KEY=\"gsk_1\"", "groq"),
])
def test_provider_choice(env_file, text, expected):
    env_file.write_text(text)
    assert choose_provider() == expected


def test_environment_variable_works_without_env_file(env_file, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_1")
    assert choose_provider() == "groq"


@pytest.mark.parametrize("text, message", [
    ("", "No API key"),
    ("GROQ_API_KEY=your_groq_api_key_here", "No API key"),
    ("GROQ_API_KEY=gsk_1\nLLM_PROVIDER=claude", "ANTHROPIC_API_KEY has no key"),
    ("GROQ_API_KEY=gsk_1\nLLM_PROVIDER=ollama", "must be claude or groq"),
])
def test_key_problems_are_explained(env_file, text, message):
    env_file.write_text(text)
    with pytest.raises(LLMError, match=message):
        choose_provider()


def test_edits_to_env_apply_without_restart(env_file):
    env_file.write_text("GROQ_API_KEY=gsk_old")
    before = fingerprint()
    env_file.write_text("GROQ_API_KEY=gsk_new")
    assert fingerprint() != before
    assert LLM()._key == "gsk_new"


@pytest.mark.parametrize("meta", [
    {"stop_reason": "refusal"}, {"stop_reason": "max_tokens"}, {"finish_reason": "length"}])
def test_incomplete_replies_are_errors(meta):
    with pytest.raises(LLMError):
        LLM._check_stop(SimpleNamespace(response_metadata=meta))
