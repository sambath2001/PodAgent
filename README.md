# PodAgent

Drop in a podcast MP3, get a summary, and ask questions about it. Everything runs locally on your machine using Whisper, FAISS, and LLaMA 3.1 via Ollama.

```
episode.mp3
    |
    v
transcribe.py   (Whisper medium)       -> data/transcripts/episode.txt
    |
    v
chunker.py      (sentence-transformers) -> embedded chunks
    |
    v
retriever.py    (FAISS index)           -> data/faiss_index/
    |
    v
agent.py        (LLaMA 3.1 8B + ReAct) -> answers your questions
```

## Setup

You need these installed before anything else:

- Python 3.11
- ffmpeg: `brew install ffmpeg`
- Ollama: download from ollama.com, then run `ollama pull llama3.1:8b`

Then clone and install:

```bash
git clone https://github.com/sambath2001/PodAgent.git
cd PodAgent
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## How to use it

**Step 1 - Transcribe your podcast:**
```bash
python src/transcribe.py data/audio/episode.mp3
```

**Step 2 - Build the search index:**
```bash
python src/retriever.py build data/transcripts/episode.txt
```

**Step 3 - Ask questions:**
```bash
python src/agent.py "What are the main topics discussed?"
```

**Or get a summary:**
```bash
python src/agent.py --summarise
```

## How it works

**Transcription:** Whisper converts the audio to text and saves it as a .txt file.

**Chunking + Embedding:** The transcript gets split into 500-token overlapping chunks. Each chunk is converted into a vector (list of numbers representing its meaning) using sentence-transformers.

**FAISS Index:** All the chunk vectors get stored in a FAISS index on disk. When you ask a question, your question also gets converted to a vector, and FAISS finds the chunks with the closest meaning.

**Agent:** A LangChain ReAct agent takes your question, searches the index, reads the relevant chunks, and uses LLaMA to write an answer. If the first search doesn't give enough context, the agent searches again with a more specific query before answering.

## Evaluating answers

If you want to compare PodAgent's answers against GPT-3.5:

```bash
export OPENAI_API_KEY=sk-...
python src/evaluate.py "your question here" "podagent answer here"
```

This scores the answer using ROUGE, BERTScore, and a GPT coherence rating out of 10.

## Project structure

```
podagent/
├── data/
│   ├── audio/          # put your mp3 files here
│   ├── transcripts/    # whisper output
│   └── faiss_index/    # saved vector index
├── src/
│   ├── transcribe.py
│   ├── chunker.py
│   ├── retriever.py
│   ├── agent.py
│   └── evaluate.py
├── notebooks/
│   └── demo.ipynb
└── requirements.txt
```

## License

MIT
