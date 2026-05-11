"""
LangChain agentic RAG loop powered by Ollama LLaMA 3.1 8B.

Architecture
------------
1. A PodcastRetriever (FAISS) exposes a LangChain Tool called "podcast_search".
2. A ChatOllama LLM (llama3.1:8b) drives a ReAct agent that can invoke
   podcast_search multiple times if the first retrieval does not provide
   enough context to answer the question.
3. A standalone summarise() helper wraps RetrievalQA for single-shot
   summaries without the agentic overhead.

Ollama must be running locally with llama3.1:8b pulled:
    ollama serve
    ollama pull llama3.1:8b
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List, Optional

# Allow imports from src/ when running this file directly.
sys.path.insert(0, str(Path(__file__).parent))

from langchain.agents import AgentExecutor, create_react_agent
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.tools import Tool
from langchain_community.vectorstores import FAISS as LCFaiss
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from sentence_transformers import SentenceTransformer

from chunker import EMBED_MODEL_NAME, EmbeddedChunk
from retriever import INDEX_DIR, PodcastRetriever, TOP_K

logger = logging.getLogger(__name__)

# ── defaults ───────────────────────────────────────────────────────────────────
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_BASE_URL = "http://localhost:11434"
MAX_AGENT_ITERATIONS = 6
MAX_AGENT_EXEC_TIME = 120  # seconds

# ── prompts ────────────────────────────────────────────────────────────────────
_REACT_SYSTEM = dedent("""
    You are PodAgent, an expert assistant that answers questions about podcast episodes.
    You have access to a semantic search tool that retrieves relevant transcript passages.

    RULES:
    - Always search before answering. Never fabricate information.
    - If the first search does not give enough detail, search again with a more specific query.
    - Cite the chunk text in your final answer when possible.
    - If the transcript does not contain relevant information, say so honestly.

    You have access to the following tools:
    {tools}

    Use the following format:
    Question: the input question you must answer
    Thought: think about what to do
    Action: the action to take, must be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... (this Thought/Action/Action Input/Observation can repeat up to 5 times)
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question

    Begin!

    Question: {input}
    Thought:{agent_scratchpad}
""").strip()

_QA_TEMPLATE = dedent("""
    You are PodAgent, a podcast research assistant.
    Use only the transcript passages below to answer the question.
    If the passages do not contain enough information, say so.

    Transcript passages:
    {context}

    Question: {question}

    Answer:
""").strip()


# ── LangChain-compatible embedding wrapper ─────────────────────────────────────
class _STEmbeddings:
    """
    Minimal LangChain Embeddings adapter for sentence-transformers.

    LangChain's FAISS integration requires an object with embed_documents()
    and embed_query() methods; this wraps SentenceTransformer to provide them.
    """

    def __init__(self, model_name: str = EMBED_MODEL_NAME) -> None:
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return vecs.tolist()

    def embed_query(self, text: str) -> List[float]:
        vec = self._model.encode([text], normalize_embeddings=True)
        return vec[0].tolist()


# ── helpers ────────────────────────────────────────────────────────────────────
def _chunks_to_lc_docs(chunks: List[EmbeddedChunk]) -> List[Document]:
    """Convert EmbeddedChunk objects to LangChain Document objects."""
    return [
        Document(
            page_content=c.text,
            metadata={"source": c.source, "chunk_index": c.chunk_index},
        )
        for c in chunks
    ]


def _build_lc_vectorstore(
    retriever: PodcastRetriever,
    embed_model_name: str = EMBED_MODEL_NAME,
) -> LCFaiss:
    """
    Wrap our custom PodcastRetriever's FAISS index in a LangChain FAISS store
    so it can be used with RetrievalQA.
    """
    embeddings = _STEmbeddings(embed_model_name)
    docs = _chunks_to_lc_docs(retriever.chunks)
    # Build a fresh LangChain FAISS store from the documents and embeddings.
    return LCFaiss.from_documents(docs, embeddings)


# ── public API ─────────────────────────────────────────────────────────────────
def build_agent(
    retriever: Optional[PodcastRetriever] = None,
    index_dir: str | Path = INDEX_DIR,
    ollama_model: str = OLLAMA_MODEL,
    ollama_base_url: str = OLLAMA_BASE_URL,
    top_k: int = TOP_K,
    temperature: float = 0.1,
    verbose: bool = False,
) -> AgentExecutor:
    """
    Construct a ReAct agent that can iteratively query the podcast index.

    Args:
        retriever:       Pre-loaded PodcastRetriever. Loaded from disk when None.
        index_dir:       Path to the FAISS index directory (used if retriever is None).
        ollama_model:    Ollama model tag to use as the LLM backbone.
        ollama_base_url: Ollama server URL.
        top_k:           Number of chunks returned per retrieval call.
        temperature:     LLM sampling temperature.
        verbose:         Show the agent's reasoning chain in the terminal.

    Returns:
        A configured LangChain AgentExecutor ready to invoke.

    Raises:
        FileNotFoundError: If the FAISS index is not found on disk.
    """
    if retriever is None:
        logger.info("Loading FAISS retriever from '%s' …", index_dir)
        retriever = PodcastRetriever.load(index_dir)

    # ── LLM ──────────────────────────────────────────────────────────────────
    llm = ChatOllama(
        model=ollama_model,
        base_url=ollama_base_url,
        temperature=temperature,
    )

    # ── retrieval tool ────────────────────────────────────────────────────────
    def _retrieve(query: str) -> str:
        """Search the podcast transcript index and return relevant passages."""
        results = retriever.query(query, top_k=top_k)
        if not results:
            return "No relevant transcript passages found for this query."
        passages = "\n\n---\n\n".join(
            f"[Chunk {chunk.chunk_index} | {chunk.source}]\n{chunk.text}"
            for chunk, _ in results
        )
        return passages

    tools = [
        Tool(
            name="podcast_search",
            func=_retrieve,
            description=(
                "Search the podcast transcript for information relevant to a question. "
                "Input: a concise search query. "
                "Output: up to 5 relevant transcript passages. "
                "Call this multiple times with different queries if needed."
            ),
        )
    ]

    # ── ReAct agent ───────────────────────────────────────────────────────────
    prompt = PromptTemplate.from_template(_REACT_SYSTEM)
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        max_iterations=MAX_AGENT_ITERATIONS,
        max_execution_time=MAX_AGENT_EXEC_TIME,
        handle_parsing_errors=True,
        return_intermediate_steps=False,
    )
    logger.info(
        "PodAgent ready (model=%s, top_k=%d, max_iter=%d)",
        ollama_model,
        top_k,
        MAX_AGENT_ITERATIONS,
    )
    return executor


def ask(
    question: str,
    agent_executor: Optional[AgentExecutor] = None,
    **build_kwargs: Any,
) -> str:
    """
    Ask a question against the podcast index using the agentic RAG loop.

    Args:
        question:       Free-text question about the podcast content.
        agent_executor: Pre-built AgentExecutor. Built fresh when None.
        **build_kwargs: Forwarded to build_agent() when agent_executor is None.

    Returns:
        The agent's final answer as a string.
    """
    if agent_executor is None:
        agent_executor = build_agent(**build_kwargs)

    logger.info("Agent question: %s", question)
    result: Dict[str, Any] = agent_executor.invoke({"input": question})
    answer: str = result.get("output", "")
    logger.info("Agent answer: %s…", answer[:120])
    return answer


def summarise(
    question: str = "Provide a concise summary of the main topics and key insights from this podcast episode.",
    retriever: Optional[PodcastRetriever] = None,
    index_dir: str | Path = INDEX_DIR,
    ollama_model: str = OLLAMA_MODEL,
    ollama_base_url: str = OLLAMA_BASE_URL,
    top_k: int = TOP_K,
    temperature: float = 0.2,
) -> str:
    """
    Single-shot summarisation via RetrievalQA (no agent loop).

    Faster than the agentic path; good for batch summarisation tasks.

    Args:
        question:        The summarisation prompt sent to the QA chain.
        retriever:       Pre-loaded PodcastRetriever. Loaded from disk when None.
        index_dir:       FAISS index directory (used if retriever is None).
        ollama_model:    Ollama model tag.
        ollama_base_url: Ollama server URL.
        top_k:           Number of chunks to retrieve as context.
        temperature:     LLM sampling temperature.

    Returns:
        The generated summary string.
    """
    if retriever is None:
        retriever = PodcastRetriever.load(index_dir)

    llm = ChatOllama(
        model=ollama_model,
        base_url=ollama_base_url,
        temperature=temperature,
    )

    lc_store = _build_lc_vectorstore(retriever)
    qa_prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=_QA_TEMPLATE,
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=lc_store.as_retriever(search_kwargs={"k": top_k}),
        chain_type_kwargs={"prompt": qa_prompt},
        return_source_documents=False,
    )

    result = qa_chain.invoke({"query": question})
    return result.get("result", "").strip()


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="PodAgent – ask questions about podcasts.")
    parser.add_argument("question", nargs="?", help="Question to answer (omit for summary).")
    parser.add_argument("--index-dir", default=str(INDEX_DIR), help="FAISS index directory.")
    parser.add_argument("--model", default=OLLAMA_MODEL, help="Ollama model tag.")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="Chunks per retrieval.")
    parser.add_argument("--summarise", action="store_true", help="Generate a summary instead.")
    parser.add_argument("--verbose", action="store_true", help="Show agent reasoning chain.")
    args = parser.parse_args()

    if args.summarise or args.question is None:
        print("\n=== PODCAST SUMMARY ===\n")
        print(summarise(index_dir=args.index_dir, ollama_model=args.model, top_k=args.top_k))
    else:
        executor = build_agent(
            index_dir=args.index_dir,
            ollama_model=args.model,
            top_k=args.top_k,
            verbose=args.verbose,
        )
        print("\n=== ANSWER ===\n")
        print(ask(args.question, agent_executor=executor))
