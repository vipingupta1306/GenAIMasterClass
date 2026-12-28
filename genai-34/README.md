# Prompting vs RAG vs fine-tuning: code + architecture (Gen AI Masterclass Ep 34, Hindi)

Companion files for the video "Why You Shouldn't Fine-Tune Facts Into Your AI (Prompting vs RAG vs Fine-Tuning with Code)" by @DecodeWithVipin1306.

| File | What it is |
|---|---|
| `prompting_rag_finetuning.py` | Every code snippet from the video in one runnable Python file, in video order, PROBLEM first then SOLUTION, with comments |
| `prompting_rag_finetuning.ipynb` | The same code as a Jupyter notebook, one cell per scene (already executed, outputs saved) |
| `prompting-rag-finetuning-architecture.png` / `.svg` | Architecture diagram: student doubt → prompt builder → retriever → LLM → answer, with the notice re-index path and the offline fine-tuning path, plus four panels (decision framework, behaviour vs knowledge, freshness, cost) and a "what breaks → why → solution in code" table |

## Run it (CPU is enough, no API key, no GPU)
```bash
conda create -n ragft python=3.11 -y
conda activate ragft
pip install numpy jupyter
python prompting_rag_finetuning.py        # or: jupyter notebook prompting_rag_finetuning.ipynb
```
Runs in under a second. It writes a small `train.jsonl` (the fine-tuning data example) into the folder you run it from.

## Please read: what is real and what is simulated
- **There is no real LLM in this file.** `simulated_llm` and `simulated_finetuned_llm` are small scripted stand-ins, so the code runs offline for everyone. They show how each approach *behaves* (a prompt changes the format, retrieval brings the fact and the source, frozen weights go stale); they say nothing about real model quality. A real model follows a good prompt most of the time, not always: keep checks like `follows_format` in your code.
- **Real computations:** cosine-similarity retrieval over a vector index (toy hashed bag-of-words embeddings in NumPy), the re-index timing, token counts (rough rule: 1 token ≈ 4 English characters), the cost maths, the JSONL file and the train/eval split.
- **All prices are illustrative placeholders.** Put in your provider's current prices before deciding anything.
- The coaching notices and dates are fictional.

## What is inside
1. The research from the opening: fine-tuning on new facts is learned slower and increases hallucinations (Gekhman et al., EMNLP 2024, arXiv 2405.05904); RAG beat unsupervised fine-tuning for knowledge injection (Ovadia et al., EMNLP 2024, arXiv 2312.05934).
2. Rohan's three requests and the "fine-tune everything" plan.
3. Behaviour with prompting: a bare doubt (75 words, format check False) vs a system prompt + one few-shot example (20 words, True).
4. Knowledge: the model invents a private date; a "fine-tuned" stand-in remembers it with no source.
5. RAG: embed the notices, retrieve by cosine similarity (N1, 0.456), answer only from context with the source.
6. Freshness: the notice changes; RAG re-embeds one notice (well under 1 ms) and answers 19 January; the fine-tuned stand-in still says 12 January.
7. Cost: `tokens × requests × price`; 4,200 vs 700 input tokens; the saving split into shorter prompt vs smaller model; volume table.
8. Fine-tuning data done right: 1,000 behaviour examples in chat-format JSONL, 900 train / 100 eval, a format check and a "no facts inside" check.
9. The decision framework as a function, `choose(need)`, run on all three requests.
10. Quiz checks (answers in the pinned comment).
11. The real OpenAI Python SDK version (chat call, RAG call, fine-tuning job), commented out and not tested here: it needs an API key and costs money.
