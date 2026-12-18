"""Local vector store. Embeddings run on this machine through Chroma's built-in model."""
import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document

from rag import config
from rag.documents import SUPPORTED, load_chunks

BATCH = 500


@dataclass
class SyncResult:
    indexed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


class VectorStore:
    def __init__(self, path: Path = config.CHROMA_DIR, embedding_function=None):
        client = chromadb.PersistentClient(str(path), Settings(anonymized_telemetry=False))
        options = {"embedding_function": embedding_function} if embedding_function else {}
        self._collection = client.get_or_create_collection(
            "documents", configuration={"hnsw": {"space": "cosine"}}, **options)

    def _rows(self) -> list[dict]:
        return self._collection.get(include=["metadatas"])["metadatas"]

    def sources(self) -> dict[str, int]:
        """Indexed file names and their chunk counts."""
        return dict(sorted(Counter(row["source"] for row in self._rows()).items()))

    def sync(self, folder: Path = config.DOCUMENTS_DIR) -> SyncResult:
        """Make the index match the folder. Unchanged files are skipped."""
        result = SyncResult()
        folder.mkdir(parents=True, exist_ok=True)
        files = {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*"))
                 if p.is_file() and p.suffix.lower() in SUPPORTED}

        rows = self._rows()
        counts = Counter(row["source"] for row in rows)
        # A file counts as up to date only if all its chunks were written.
        current = {row["source"]: row["digest"] for row in rows
                   if counts[row["source"]] == row["total"]}

        for name in sorted(counts.keys() - files.keys()):
            self._collection.delete(where={"source": name})
            result.removed.append(name)

        for name, path in files.items():
            chunks = []
            try:
                data = path.read_bytes()
                settings = f"{config.CHUNK_SIZE}/{config.CHUNK_OVERLAP}".encode()
                digest = hashlib.sha256(settings + data).hexdigest()
                if current.get(name) == digest:
                    continue
                chunks = load_chunks(name, data)
            except Exception as exc:  # one unreadable file must not block the others
                result.errors[name] = str(exc)
            if name in counts:
                self._collection.delete(where={"source": name})
            if chunks:
                self._add(name, digest, chunks)
                result.indexed.append(name)
        return result

    def _add(self, name: str, digest: str, chunks: list[Document]) -> None:
        for start in range(0, len(chunks), BATCH):
            batch = chunks[start:start + BATCH]
            self._collection.add(
                ids=[f"{name}#{start + i}" for i in range(len(batch))],
                documents=[c.page_content for c in batch],
                metadatas=[{**c.metadata, "digest": digest, "total": len(chunks)} for c in batch])

    def search(self, query: str, k: int = config.TOP_K) -> list[Document]:
        found = self._collection.query(query_texts=[query], n_results=k)
        return [Document(id=id_, page_content=text,
                         metadata={"source": meta["source"], "location": meta["location"]})
                for id_, text, meta in zip(found["ids"][0], found["documents"][0],
                                           found["metadatas"][0])]
