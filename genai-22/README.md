# Evaluating RAG: code + architecture (Gen AI Masterclass Ep 22, Hindi)

Companion files for the video "Why Do "Hallucination-Free" AI Tools Still Get 1 in 6 Wrong? (RAG Evaluation with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `rag_evaluation.py` | Every code snippet from the video in one runnable Python file, in video order, with comments |
| `rag_evaluation.ipynb` | The same code as a Jupyter notebook, one section per scene |
| `rag-evaluation-architecture.png` / `.svg` | Architecture diagram: one test case followed through golden set → retrieve → generate → judge → report/CI, with the real data at each step and the metrics it produces |

## Run it
```bash
conda create -n rageval python=3.11 -y
conda activate rageval
pip install openai pydantic

python rag_evaluation.py            # offline: tiny in-memory corpus + rule-based stand-in judge, no API key

export OPENAI_API_KEY="sk-..."      # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
python rag_evaluation.py --live     # real generation (gpt-4o-mini) and real LLM judge (gpt-4o)
```
In the notebook, set `LIVE = True` in the first code cell for the real judge.

## What is inside
1. The problem in code: the 3-question vibe check, exact match, a noisy 1-10 score.
2. A golden test set: questions, relevant chunk ids, must-say facts, not-in-docs questions.
3. Retrieval metrics: hit rate@k, precision@k, recall@k, reciprocal rank (MRR).
4. Faithfulness with an LLM-as-judge (claims checked against the context).
5. Answer relevance (a faithful answer to the wrong question).
6. A reliable judge: binary, temperature 0, Pydantic schema, reason before verdict, a different model, agreement with human labels.
7. `evaluate()` report + a CI gate (`assert faith >= 0.90`).
8. Hidden details: worst rows, refusal rate, keeping the test set fresh.

Plug in your own RAG: replace `retrieve()` and `generate()` (for example `search()` and `rag()` from Ep 19) and write your own `golden` list from real user questions.
