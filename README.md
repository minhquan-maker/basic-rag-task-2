# ragkg

**Two ways to answer questions from documents, side by side.** One searches for similar passages (vector RAG). The other first turns the documents into a knowledge graph and follows its links (KG-RAG). Both use the same nine documents, so you can see where each one helps.

![Python](https://img.shields.io/badge/Python_3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector_store-F97316?style=flat-square)
![NetworkX](https://img.shields.io/badge/NetworkX-graph-2563EB?style=flat-square)
[![Tiếng Việt](https://img.shields.io/badge/README-Tiếng_Việt-6B7280?style=flat-square)](README.vi.md)

```mermaid
flowchart LR
    D["Documents"] --> C["Chunks"]
    C --> E["Embeddings<br/>ChromaDB"]
    C --> T["Facts found by the LLM<br/>subject, relation, object"]
    T --> G["Knowledge graph<br/>NetworkX"]
    Q["Question"] --> E
    Q --> G
    E --> V["Closest passages"]
    G --> K["Linked facts +<br/>source passages"]
    V --> A1["Vector RAG answer"]
    K --> A2["KG-RAG answer"]
```

There is no LangChain or LlamaIndex: each step is written by hand on basic libraries, so you can read what it does.

## Which one to use

| Question | Better fit | Why |
|---|---|---|
| "When was Alan Turing born?" | Vector RAG | The answer sits in one passage; much cheaper to index |
| "Where was the head of the organisation that created AlphaGo born?" | KG-RAG | The answer joins facts from several documents |

KG-RAG pays for this up front: it calls the LLM once for every chunk while indexing.

## Run it

You need Python 3.10+ and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # add GEMINI_API_KEY
```

| Command | What it does |
|---|---|
| `ragkg index` | Builds the vector index and the graph |
| `ragkg ask "..."` | Asks a question |
| `ragkg ask "..." --mode kg --no-answer` | Shows only what the graph finds |
| `ragkg chat` | Asks several questions in a row |
| `ragkg graph` | Prints the facts and writes the graph to `storage/kg.html` |
| `ragkg eval` | Compares both pipelines on 10 questions |
| `pytest` | 21 tests, no key needed |

The sample documents in `data/` are in Vietnamese and cover AI researchers such as Turing, Hinton and LeCun. To use your own, put `.txt` or `.md` files there and index again.

## Choices worth knowing

- **Only new text is processed.** Chunks and extracted facts are cached by content, so editing one file costs only the changed chunks.
- **Names are matched in three steps:** the exact name in the question, then names the LLM picks out, then embeddings as a last resort.
- **Short names are merged with care.** "Hinton" becomes "Geoffrey Hinton" only when there is a single candidate.
- **Popular nodes do not flood the prompt.** The search does not expand past nodes with too many links.
- **Source passages travel with the facts,** so every answer can be traced back.

## Results and limits

**No results are published yet.** `ragkg eval` has not been run against the real Gemini API. It measures whether the needed files were found and whether the answer contains the expected words; ten questions show a trend, not a proof.

- The graph is only as good as the facts the LLM extracts, and relation names can vary.
- Merging by name can still join two different things. Turn it off with `ALIAS_MERGE=false`.
- There is no reranking, keyword search or chat memory.
- The tests use a fake provider; the Gemini calls themselves are not tested.

## Files

| Path | Content |
|---|---|
| `ragkg/vector_rag.py` | Pipeline 1 |
| `ragkg/graph_rag.py`, `graph.py`, `extract.py`, `resolve.py` | Pipeline 2: graph, extraction, name merging |
| `ragkg/providers/gemini.py` | The LLM and embeddings; add a class here to use another provider |
| `ragkg/evaluate.py`, `eval/questions.jsonl` | The comparison |
| `data/`, `tests/` | Sample documents, tests |

The design is described in more detail in the [Vietnamese README](README.vi.md).
