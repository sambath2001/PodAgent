"""
Text chunking and sentence-transformer embedding pipeline.

Loads a plain-text transcript, splits it into overlapping windows with
LangChain's RecursiveCharacterTextSplitter, and embeds each chunk with a
sentence-transformers model.  Returns lightweight EmbeddedChunk dataclasses
that are consumed by the FAISS indexer in retriever.py.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ── defaults ──────────────────────────────────────────────────────────────────
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# We work in *character* counts throughout because
# RecursiveCharacterTextSplitter operates on characters.
# 1 token ≈ 4 characters is a reasonable approximation for English podcast speech.
TOKENS_TO_CHARS = 4
CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50

# ── data model ────────────────────────────────────────────────────────────────
@dataclass
class EmbeddedChunk:
    """A single transcript window together with its dense embedding vector."""

    text: str
    embedding: np.ndarray
    chunk_index: int
    source: str = "unknown"
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")
        return (
            f"EmbeddedChunk(index={self.chunk_index}, "
            f"source='{self.source}', "
            f"text='{preview}…')"
        )


# ── core functions ────────────────────────────────────────────────────────────
def load_transcript(transcript_path: str | Path) -> str:
    """
    Read a plain-text transcript from disk.

    Args:
        transcript_path: Path to the .txt transcript file.

    Returns:
        Full transcript as a single string.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(transcript_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Transcript not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    logger.debug("Loaded transcript '%s' (%d chars)", path.name, len(text))
    return text


def chunk_transcript(
    text: str,
    chunk_size_tokens: int = CHUNK_SIZE_TOKENS,
    chunk_overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> List[str]:
    """
    Split transcript text into overlapping chunks.

    Uses LangChain's RecursiveCharacterTextSplitter with a hierarchy of
    separators that respects paragraph > sentence > word boundaries before
    splitting mid-word as a last resort.

    Args:
        text:                 Full transcript string.
        chunk_size_tokens:    Target window size in tokens (≈ characters / 4).
        chunk_overlap_tokens: Overlap between consecutive windows in tokens.

    Returns:
        Ordered list of non-empty text chunks.

    Raises:
        ValueError: If the input text is empty.
    """
    if not text.strip():
        raise ValueError("Cannot chunk an empty transcript.")

    char_size = chunk_size_tokens * TOKENS_TO_CHARS
    char_overlap = chunk_overlap_tokens * TOKENS_TO_CHARS

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=char_size,
        chunk_overlap=char_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
        strip_whitespace=True,
    )
    chunks = [c for c in splitter.split_text(text) if c.strip()]
    logger.info(
        "Split %d chars into %d chunks  (size≈%d tokens, overlap≈%d tokens)",
        len(text),
        len(chunks),
        chunk_size_tokens,
        chunk_overlap_tokens,
    )
    return chunks


def embed_chunks(
    chunks: List[str],
    model_name: str = EMBED_MODEL_NAME,
    source: str = "unknown",
    batch_size: int = 64,
    device: Optional[str] = None,
) -> List[EmbeddedChunk]:
    """
    Encode a list of text chunks into dense embedding vectors.

    Args:
        chunks:     Ordered list of text windows to embed.
        model_name: sentence-transformers model identifier.
        source:     Provenance label attached to each EmbeddedChunk.
        batch_size: Encoding batch size (tune for VRAM / RAM).
        device:     'cpu', 'cuda', or None (auto-detect).

    Returns:
        List of EmbeddedChunk objects, one per input chunk, in order.

    Raises:
        ValueError: If chunks list is empty.
    """
    if not chunks:
        raise ValueError("Cannot embed an empty list of chunks.")

    logger.info("Loading sentence-transformers model '%s' …", model_name)
    kwargs: dict = {}
    if device:
        kwargs["device"] = device
    model = SentenceTransformer(model_name, **kwargs)

    logger.info("Embedding %d chunks (batch_size=%d) …", len(chunks), batch_size)
    embeddings: np.ndarray = model.encode(
        chunks,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine similarity via dot product
    )

    return [
        EmbeddedChunk(
            text=chunk,
            embedding=emb,
            chunk_index=i,
            source=source,
        )
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
    ]


def process_transcript(
    transcript_path: str | Path,
    chunk_size_tokens: int = CHUNK_SIZE_TOKENS,
    chunk_overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    embed_model: str = EMBED_MODEL_NAME,
    device: Optional[str] = None,
) -> List[EmbeddedChunk]:
    """
    Full pipeline convenience wrapper: load → chunk → embed.

    Args:
        transcript_path:      Path to a .txt transcript file.
        chunk_size_tokens:    Target chunk size in tokens.
        chunk_overlap_tokens: Overlap in tokens.
        embed_model:          sentence-transformers model name.
        device:               Torch device override.

    Returns:
        List of EmbeddedChunk objects ready to be inserted into a FAISS index.
    """
    path = Path(transcript_path)
    text = load_transcript(path)
    chunks = chunk_transcript(text, chunk_size_tokens, chunk_overlap_tokens)
    return embed_chunks(chunks, embed_model, source=path.name, device=device)
