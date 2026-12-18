"""Settings, read from .env where they are secret or likely to change."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DOCUMENTS_DIR = ROOT / "data" / "documents"
CHROMA_DIR = ROOT / "chroma_db"

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL") or "claude-opus-5-5"
GROQ_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"

# The local embedding model reads at most 256 tokens, so chunks stay below that.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

TOP_K = 4          # chunks fetched per search
MAX_SEARCHES = 3   # first search + up to two rewritten ones
HISTORY_MESSAGES = 6
