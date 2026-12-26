# RAG Document Assistant

Semantic search over PDF documents, returning the source file and page number
for every result. Embeddings and search run locally.

**Status:** search, cited answers and retrieval evaluation work.

## How it works

PDF → text extraction → overlapping chunks per page → embeddings → ChromaDB → top-K search

- **Chunking:** 180 words with a 30-word overlap, within a single page
- **Embeddings:** `intfloat/e5-small-v2` with `query:` / `passage:` prefixes
- **Vector store:** ChromaDB, cosine distance

## Usage (Windows)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m rag.ingest
.\.venv\Scripts\python.exe -c "from rag.store import search; print(search('What are the CSF Tiers?'))"
ollama pull llama3.2:3b
.\.venv\Scripts\python.exe -m rag.generate "What is confabulation in generative AI?"
```
## Evaluation

17 questions, each labeled with the PDF pages that answer it. A question counts
as a hit at K if any correct page appears in the top K chunks.

| Version | Recall@1 | Recall@3 | Recall@5 | MRR@5 |
|---|---|---|---|---|
| Baseline | 0.65 | 0.82 | 0.88 | 0.75 |

Questions were drafted with AI assistance and partly verified by hand.
The set is small: one question changes Recall by about 0.06.

Run it with `python -m eval.evaluate`.

## Data

Three public NIST publications: AI 100-1, AI 600-1 and CSWP 29.

## Known issues

- Ligatures in extracted text (such as the single-character "fi") are not normalized
- Bibliography pages can appear in the top results
- Repeated page headers are included in chunks

## Roadmap

- Next: evaluation of token usage, tests, CI, Docker
- Later: reranking, hybrid search (BM25 + vector), OCR and multimodal input
- Later: LangGraph agent, Gradio demo on Hugging Face Spaces