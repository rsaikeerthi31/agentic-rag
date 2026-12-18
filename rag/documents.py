"""Read PDF, Markdown and text files and split them into chunks that can be cited."""
import io
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag import config

SUPPORTED = {".pdf", ".md", ".txt"}
_HEADINGS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def _sections(name: str, data: bytes) -> list[tuple[str, str]]:
    """Return (location, text) pairs: one per PDF page or Markdown section."""
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        pages = PdfReader(io.BytesIO(data)).pages
        return [(f"page {n}", page.extract_text() or "") for n, page in enumerate(pages, 1)]
    text = data.decode("utf-8-sig", errors="replace")
    if suffix == ".md":
        parts = MarkdownHeaderTextSplitter(_HEADINGS).split_text(text)
        return [(" > ".join(part.metadata.values()), part.page_content) for part in parts]
    return [("", text)]


def load_chunks(name: str, data: bytes) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    is_markdown = name.lower().endswith(".md")
    chunks = []
    for location, text in _sections(name, data):
        # A Markdown heading goes into the text too: it is often the only mention of the topic.
        heading = f"{location}\n" if is_markdown and location else ""
        for piece in splitter.split_text(text):
            chunks.append(Document(page_content=heading + piece,
                                   metadata={"source": name, "location": location}))
    if not chunks:
        raise ValueError("no text found (a scanned PDF needs OCR first)")
    return chunks
