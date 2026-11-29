# Advanced RAG: code + architecture (Gen AI Masterclass Ep 21, Hindi)

Companion files for the video "Why Does 30-Year-Old Keyword Search Still Beat AI Search? (Advanced RAG: Hybrid Search, Reranking & Query Rewriting with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `advanced_rag.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `advanced_rag.ipynb` | The same code as a Jupyter notebook, one section per scene |
| `advanced-rag-architecture.png` / `.svg` | Architecture diagram: ingestion (BM25 + vector index) and the 6-step query pipeline |

## Run it (offline, no API key needed)
```bash
conda create -n advrag python=3.11 -y
conda activate advrag
pip install rank_bm25 numpy jupyter
python advanced_rag.py          # or: jupyter notebook advanced_rag.ipynb
```
Offline mode uses a toy embedder (blind to codes and numbers, like the problem in the video), a stub LLM and a stub reranker, so you can watch every step on Rohan's six demo chunks.

## Real models (optional)
```bash
pip install openai sentence-transformers
export OPENAI_API_KEY="sk-..."      # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
export USE_REAL_MODELS=1            # PowerShell: $env:USE_REAL_MODELS="1"
python advanced_rag.py
```
Uses `text-embedding-3-small`, `gpt-4o-mini` and the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (English). For Hindi chunks switch to `BAAI/bge-reranker-v2-m3`.

## What is inside
1. Problem in code: vector-only search (17-A above 17-B, Class 12 above Class 10).
2. BM25 with `rank_bm25`: the `split()` tokenizer bug and the regex tokenizer solution.
3. Hybrid search: why `cosine + bm25` fails, and Reciprocal Rank Fusion (k = 60) + the quiz.
4. Reranking with a cross-encoder: retrieve 50, rerank to 5.
5. Query rewriting for follow-ups, keeping codes, searching original + rewritten.
6. Grounding with citations and `check_citations()`.
7. The full `advanced_rag()` pipeline.
8. Hidden details: Hindi tokens, multilingual reranker, the same filter on every search path.
