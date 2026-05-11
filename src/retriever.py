"""
FAISS vector store: build, persist, and query embedded podcast chunks.

PodcastRetriever wraps a faiss.IndexFlatIP (inner-product / cosine similarity
when embeddings are L2-normalised) and provides a clean query() interface
that returns the top-k EmbeddedChunk objects for any free-text question.

Typical usage
-------------
# Build once
retriever = PodcastRetriever()
retriever.build_index(embedded_chunks)
retriever.save()

# Load later
retriever = PodcastRetriever.load()
results = retriever.query("What did the guest say about neural scaling laws?")
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Allow running this file directly from the src/ directory.
sys.path.insert(0, str(Path(__file__).parent))
from chunker import EMBED_MODEL_NAME, EmbeddedChunk

logger = logging.getLogger(__name__)

INDEX_DIR = Path(__file__).parent.parent / "data" / "faiss_index"
INDEX_FILE = "index.faiss"
METADATA_FILE = "metadata.pkl"
TOP_K = 5


class PodcastRetriever:
    """
    Semantic retriever backed by a FAISS flat index.

    Embeddings are expected to be L2-normalised (as produced by chunker.py
    with normalize_embeddings=True), so inner-product search is equivalent to
    cosine similarity and yields scores in [0, 1] where higher is better.
    """

    def __init__(
        self,
        embed_model_name: str = EMBED_MODEL_NAME,
        device: Optional[str] = None,
    ) -> None:
        self._embed_model_name = embed_model_name
        self._device = device
        self._embed_model: Optional[SentenceTransformer] = None  # lazy-loaded
        self.index: Optional[faiss.Index] = None
        self.chunks: List[EmbeddedChunk] = []

    # ── lazy model loader ──────────────────────────────────────────────────────
    @property
    def embed_model(self) -> SentenceTransformer:
        if self._embed_model is None:
            logger.info("Loading embedding model '%s' …", self._embed_model_name)
            kwargs: dict = {}
            if self._device:
                kwargs["device"] = self._device
            self._embed_model = SentenceTransformer(self._embed_model_name, **kwargs)
        return self._embed_model

    # ── index construction ─────────────────────────────────────────────────────
    def build_index(self, embedded_chunks: List[EmbeddedChunk]) -> None:
        """
        Construct an in-memory FAISS IndexFlatIP from pre-embedded chunks.

        Args:
            embedded_chunks: Output of chunker.embed_chunks(); must be non-empty.

        Raises:
            ValueError: If embedded_chunks is empty.
        """
        if not embedded_chunks:
            raise ValueError("Cannot build index from an empty chunk list.")

        self.chunks = embedded_chunks
        dim: int = embedded_chunks[0].embedding.shape[0]

        # IndexFlatIP = exact nearest-neighbour by inner product.
        # With L2-normalised vectors this equals cosine similarity.
        self.index = faiss.IndexFlatIP(dim)

        vectors = np.stack(
            [c.embedding for c in embedded_chunks], dtype=np.float32
        )
        self.index.add(vectors)

        logger.info(
            "FAISS index built: %d vectors, dim=%d",
            self.index.ntotal,
            dim,
        )

    def add_chunks(self, embedded_chunks: List[EmbeddedChunk]) -> None:
        """
        Incrementally add new chunks to an existing index.

        Args:
            embedded_chunks: Additional chunks to insert.

        Raises:
            RuntimeError: If build_index() has not been called yet.
        """
        if self.index is None:
            raise RuntimeError("Call build_index() before add_chunks().")

        start = len(self.chunks)
        self.chunks.extend(embedded_chunks)

        vectors = np.stack(
            [c.embedding for c in embedded_chunks], dtype=np.float32
        )
        self.index.add(vectors)
        logger.info(
            "Added %d chunks (total: %d)", len(embedded_chunks), self.index.ntotal
        )
        # Fix chunk indices for the newly added chunks.
        for i, chunk in enumerate(self.chunks[start:], start=start):
            chunk.chunk_index = i

    # ── persistence ────────────────────────────────────────────────────────────
    def save(self, index_dir: str | Path = INDEX_DIR) -> None:
        """
        Persist the FAISS index and chunk metadata to disk.

        Args:
            index_dir: Directory to write index.faiss and metadata.pkl.

        Raises:
            RuntimeError: If no index has been built yet.
        """
        if self.index is None:
            raise RuntimeError("No index to save. Call build_index() first.")

        idx_dir = Path(index_dir)
        idx_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(idx_dir / INDEX_FILE))
        with open(idx_dir / METADATA_FILE, "wb") as fh:
            pickle.dump(self.chunks, fh, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info(
            "Saved FAISS index (%d vectors) to '%s'", self.index.ntotal, idx_dir
        )

    @classmethod
    def load(
        cls,
        index_dir: str | Path = INDEX_DIR,
        embed_model_name: str = EMBED_MODEL_NAME,
        device: Optional[str] = None,
    ) -> "PodcastRetriever":
        """
        Load a previously saved FAISS index from disk.

        Args:
            index_dir:       Directory containing index.faiss and metadata.pkl.
            embed_model_name: sentence-transformers model (must match build-time).
            device:          Torch device override for the embedding model.

        Returns:
            Fully initialised PodcastRetriever ready to query.

        Raises:
            FileNotFoundError: If the index directory or files are missing.
        """
        idx_dir = Path(index_dir)
        index_file = idx_dir / INDEX_FILE
        meta_file = idx_dir / METADATA_FILE

        missing = [p for p in (index_file, meta_file) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Index files not found: {missing}. "
                "Run the indexing pipeline first (see retriever.py --help)."
            )

        retriever = cls(embed_model_name=embed_model_name, device=device)
        retriever.index = faiss.read_index(str(index_file))
        with open(meta_file, "rb") as fh:
            retriever.chunks = pickle.load(fh)

        logger.info(
            "Loaded FAISS index: %d vectors from '%s'",
            retriever.index.ntotal,
            idx_dir,
        )
        return retriever

    # ── querying ───────────────────────────────────────────────────────────────
    def query(
        self,
        question: str,
        top_k: int = TOP_K,
    ) -> List[Tuple[EmbeddedChunk, float]]:
        """
        Retrieve the most relevant chunks for a free-text question.

        Args:
            question: Natural language query string.
            top_k:    Maximum number of results to return.

        Returns:
            List of (EmbeddedChunk, similarity_score) tuples, best-first.
            Scores are cosine similarities in [0, 1] (higher = more relevant).

        Raises:
            RuntimeError:  If no index is loaded.
            ValueError:    If question is empty.
        """
        if self.index is None:
            raise RuntimeError(
                "No index loaded. Call build_index() or PodcastRetriever.load()."
            )
        if not question.strip():
            raise ValueError("Query question must not be empty.")

        query_vec = self.embed_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        actual_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vec, actual_k)

        results: List[Tuple[EmbeddedChunk, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))

        logger.debug(
            "Query '%s…' returned %d results (top score=%.3f)",
            question[:50],
            len(results),
            results[0][1] if results else 0.0,
        )
        return results

    def query_texts(self, question: str, top_k: int = TOP_K) -> List[str]:
        """
        Convenience wrapper returning only the chunk text strings.

        Args:
            question: Natural language query string.
            top_k:    Maximum number of results to return.

        Returns:
            Ordered list of the most relevant chunk texts.
        """
        return [chunk.text for chunk, _ in self.query(question, top_k)]

    def __repr__(self) -> str:
        n = self.index.ntotal if self.index else 0
        return f"PodcastRetriever(vectors={n}, model='{self._embed_model_name}')"


# ── CLI helper ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build or query a PodAgent FAISS index.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build_p = sub.add_parser("build", help="Build index from a transcript.")
    build_p.add_argument("transcript", help="Path to .txt transcript file.")
    build_p.add_argument("--index-dir", default=str(INDEX_DIR))

    query_p = sub.add_parser("query", help="Query an existing index.")
    query_p.add_argument("question", help="Question to answer.")
    query_p.add_argument("--index-dir", default=str(INDEX_DIR))
    query_p.add_argument("--top-k", type=int, default=TOP_K)

    args = parser.parse_args()

    if args.cmd == "build":
        from chunker import process_transcript

        chunks = process_transcript(args.transcript)
        r = PodcastRetriever()
        r.build_index(chunks)
        r.save(args.index_dir)
        print(f"Index built with {len(chunks)} chunks and saved to {args.index_dir}")

    elif args.cmd == "query":
        r = PodcastRetriever.load(args.index_dir)
        results = r.query(args.question, top_k=args.top_k)
        for rank, (chunk, score) in enumerate(results, 1):
            print(f"\n{'─'*60}")
            print(f"[{rank}] score={score:.3f}  source={chunk.source}  idx={chunk.chunk_index}")
            print(chunk.text)
