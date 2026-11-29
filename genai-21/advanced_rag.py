"""
Advanced RAG: hybrid search, RRF, reranking, query rewriting, grounded citations
Gen AI Masterclass Ep 21 (Hindi) - @DecodeWithVipin1306

Every snippet shown in the video, in one runnable file, in video order.
For every concept: PROBLEM in code first, then the SOLUTION in code.

  1. Problem: vector-only search (Form 17-A beats 17-B, Class 12 beats Class 10)
  2. Keyword search with BM25 (problem: split() tokenizer, solution: regex tokenizer)
  3. Hybrid search: adding scores (problem) vs Reciprocal Rank Fusion (solution)
  4. Reranking with a cross-encoder (two stages: 50 candidates -> top 5)
  5. Query rewriting for follow-up questions (+ keep codes, search original too)
  6. Grounding with citations + a citation check in code
  7. The full advanced_rag() pipeline
  8. Hidden details: Hindi tokens, multilingual reranker, filters on every path

Runs OFFLINE by default (toy embeddings, stub LLM, stub reranker) so you can see
every step without API keys or model downloads:
    pip install rank_bm25 numpy
    python advanced_rag.py

Real mode (optional):
    pip install rank_bm25 numpy openai sentence-transformers
    export OPENAI_API_KEY="sk-..."        (PowerShell: $env:OPENAI_API_KEY="sk-...")
    export USE_REAL_MODELS=1
    python advanced_rag.py
Real mode uses text-embedding-3-small, gpt-4o-mini and the cross-encoder
"cross-encoder/ms-marco-MiniLM-L-6-v2" (English). For Hindi chunks use
"BAAI/bge-reranker-v2-m3" (multilingual), see section 8.
"""

import os
import re
import zlib

import numpy as np
from rank_bm25 import BM25Okapi

REAL = os.getenv("USE_REAL_MODELS") == "1"

# tokenizer for BM25 (section 2) and hidden detail 1 (section 8): keeps codes like 17-b,
# drops punctuation, and covers Devanagari letters + matras (U+0900-U+0963, U+0966-U+097F, skips "।")
TOKEN = re.compile(r"[\w\u0900-\u0963\u0966-\u097F]+(?:-[\w\u0900-\u0963\u0966-\u097F]+)*")

# -----------------------------------------------------------------------------
# Rohan's chunks (illustrative school circulars, already chunked as in Ep 20)
# -----------------------------------------------------------------------------
CHUNKS = [
    {"id": 1, "text": "Form 17-A: Class 10 exam form, last date 30-11-2025.",
     "file": "circular-nov.pdf", "page": 1, "role": "student"},
    {"id": 2, "text": "Form 17-B: Class 12 exam form, last date 15-12-2025.",
     "file": "circular-nov.pdf", "page": 1, "role": "student"},
    {"id": 3, "text": "Class 12 Science practical के कुल अंक 30 होंगे, theory के 70।",
     "file": "marks-2025.pdf", "page": 2, "role": "student"},
    {"id": 4, "text": "Class 10 Science practical के कुल अंक 40 होंगे, theory के 60।",
     "file": "marks-2025.pdf", "page": 2, "role": "student"},
    {"id": 5, "text": "Exam fees can be paid online through the school portal.",
     "file": "fees.pdf", "page": 1, "role": "student"},
    {"id": 6, "text": "Answer key Class 10 Science practical: Q1 (b), Q2 (d).",
     "file": "answer-key.pdf", "page": 1, "role": "teacher"},
]
TEXTS = [c["text"] for c in CHUNKS]


# =============================================================================
# Embeddings (toy offline version, or OpenAI in real mode)
# =============================================================================
def _toy_embed(text):
    """Toy stand-in for an embedding model. Like a real one, it captures the
    general meaning (words) but is nearly blind to codes and numbers:
    tokens that contain a digit are ignored. That is exactly why
    'Form 17-A' and 'Form 17-B' look almost the same to it."""
    words = [w for w in TOKEN.findall(text.lower()) if not any(ch.isdigit() for ch in w)]
    vec = np.zeros(256)
    for w in words:
        vec[zlib.crc32(w.encode()) % 256] += 1.0
    n = np.linalg.norm(vec)
    return vec / n if n else vec


if REAL:
    from openai import OpenAI
    client = OpenAI()

    def embed(text):
        r = client.embeddings.create(model="text-embedding-3-small", input=text)
        return np.array(r.data[0].embedding)
else:
    embed = _toy_embed

CHUNK_VECS = np.array([embed(t) for t in TEXTS])


# =============================================================================
# 1. PROBLEM IN CODE: vector-only search
# =============================================================================
def vector_search(query, k=4, allowed=None):
    """The Ep 19 search: embed the query, cosine similarity (dot product of
    unit vectors), top k. `allowed` = ids that pass the metadata filter."""
    sims = CHUNK_VECS @ embed(query)
    order = [i for i in np.argsort(-sims, kind="stable") if allowed is None or CHUNKS[i]["id"] in allowed]
    return [CHUNKS[i]["id"] for i in order[:k]]

STUDENT = {c["id"] for c in CHUNKS if c["role"] == "student"}   # metadata filter from Ep 20

print("=== 1. Vector-only search (problem) ===")
print("  'Form 17-B last date'      ->", vector_search("Form 17-B last date", allowed=STUDENT))
print("  'Class 10 practical marks' ->", vector_search("Class 10 science practical marks", allowed=STUDENT))
print("  'और theory के?'            ->", vector_search("और theory के?", allowed=STUDENT))
# -> [1, 2, ...] and [3, 4, ...]: 17-A above 17-B, Class 12 above Class 10.
# The toy embedder cannot see '17-B' or '10' at all (exact tie, first one wins).
# With a real model the scores are close too (e.g. 0.91 vs 0.90, illustrative).


# =============================================================================
# 2. KEYWORD SEARCH WITH BM25
# =============================================================================
print("\n=== 2. BM25 keyword search ===")

# problem: lower().split() keeps punctuation, so the chunk token is '17-b:'
bm25_naive = BM25Okapi([t.lower().split() for t in TEXTS])
print("  split() scores :", [round(float(s), 2) for s in bm25_naive.get_scores("form 17-b last date".split())])
# -> [1.87, 1.87, 0, 0, 0, 0]   17-A and 17-B tie again

# solution: the regex tokenizer TOKEN (defined at the top) drops punctuation
# but keeps codes like 17-b

def tokenize(text):
    return TOKEN.findall(text.lower())

bm25 = BM25Okapi([tokenize(t) for t in TEXTS])
print("  regex scores   :", [round(float(s), 2) for s in bm25.get_scores(tokenize("Form 17-B last date"))])
# -> [2.12, 3.5, 0, 0, 0, 0]    17-B clearly first

def keyword_search(query, k=4, allowed=None):
    scores = bm25.get_scores(tokenize(query))
    order = [i for i in np.argsort(-scores, kind="stable")
             if scores[i] > 0 and (allowed is None or CHUNKS[i]["id"] in allowed)]
    return [CHUNKS[i]["id"] for i in order[:k]]

print("  keyword_search('Form 17-B last date') ->", keyword_search("Form 17-B last date"))
# Elasticsearch / OpenSearch already use BM25 as their default scoring.


# =============================================================================
# 3. HYBRID SEARCH: merge the two lists
# =============================================================================
print("\n=== 3. Hybrid search ===")

# problem: the scores live on different scales.
# cosine similarity is mostly 0..1, a BM25 score can be 12 or more,
# so `cosine + bm25` lets BM25 win every time.
print("  cosine 0.82 + bm25 12.4 =", 0.82 + 12.4, " (the vector signal disappears)")

# solution: Reciprocal Rank Fusion, uses only the rank, never the raw score
def rrf(*ranked_lists, k=60):
    scores = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

q = "Form 17-B last date"
kw, vec = keyword_search(q, 50), vector_search(q, 50)
print("  keyword:", kw, " vector:", vec[:4], " -> RRF:", rrf(kw, vec)[:4])
# 17-B (id 2) is 1st in keyword, 2nd in vector; 17-A (id 1) is the reverse.
# Both get 1/61 + 1/62 = 0.0325: a tie at the top, both far above chunks that
# only one search found. The reranker breaks the tie (section 4).

# the quiz from the video: X = rank 2 keyword + rank 4 vector, Y = rank 1 vector only
print("  quiz: X =", round(1 / 62 + 1 / 64, 4), " Y =", round(1 / 61, 4), "->", rrf(["A", "X"], ["Y", "B", "C", "X"])[:2])
# X = 0.0318, Y = 0.0164 -> X ranks above Y


# =============================================================================
# 4. RERANKING WITH A CROSS-ENCODER
# =============================================================================
print("\n=== 4. Reranking ===")
# bi-encoder (embedding model): question and chunk are encoded SEPARATELY, then compared.
# cross-encoder (reranker): reads question + chunk TOGETHER and returns a relevance score.

if REAL:
    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def rerank_scores(question, texts):
        return reranker.predict([(question, t) for t in texts])
else:
    def rerank_scores(question, texts):
        """Offline stub: rewards chunks that also match the question's exact
        numbers and codes (what a cross-encoder notices by reading both together)."""
        q_codes = set(re.findall(r"\d+(?:-\w+)?", question.lower()))
        out = []
        for t in texts:
            t_codes = set(re.findall(r"\d+(?:-\w+)?", t.lower()))
            out.append(len(q_codes & t_codes) + 0.1 * len(set(tokenize(question)) & set(tokenize(t))))
        return out

def rerank(question, ids, top=5):
    texts = [CHUNKS[i - 1]["text"] for i in ids]
    scores = rerank_scores(question, texts)
    ranked = sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in ranked[:top]]

q = "Class 10 science practical marks"
candidates = rrf(keyword_search(q, 50, STUDENT), vector_search(q, 50, STUDENT))   # stage 1: fast, ~50 candidates
print("  before rerank:", candidates[:4])
print("  after rerank :", rerank(q, candidates))                 # stage 2: slow but accurate, top 5
# Class 10 (id 4) is now first.
q2 = "Form 17-B last date"
c2 = rrf(keyword_search(q2, 50, STUDENT), vector_search(q2, 50, STUDENT))
print("  17-B before  :", c2[:2], "(tie)")
print("  17-B after   :", rerank(q2, c2)[:2])     # 17-B (id 2) first
# Why not a cross-encoder over the whole DB? 10 lakh chunks = 10 lakh pairs per question.


# =============================================================================
# 5. QUERY REWRITING
# =============================================================================
print("\n=== 5. Query rewriting ===")

REWRITE_PROMPT = """Rewrite the last user question as ONE standalone search query
that makes sense without the chat. Keep codes, numbers and names EXACTLY as written
(for example 'Form 17-B', 'Class 10'). Return only the query."""

def llm(prompt):
    if REAL:
        r = client.chat.completions.create(model="gpt-4o-mini",
                                           messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content.strip()
    # offline stub, so the demo runs without a key
    if "standalone" in prompt:
        return "Class 10 science theory के कितने marks हैं?"
    return "Class 10 Science practical के कुल अंक 40 होंगे [1]। Theory के 60 होंगे [1]।"

def rewrite(history, question):
    chat = "\n".join(f"{role}: {text}" for role, text in history)
    return llm(f"{REWRITE_PROMPT}\n\nChat:\n{chat}\n\nLast question: {question}")

history = [("user", "Class 10 science practical के marks?"), ("assistant", "40 marks [1]")]
question = "और theory के?"
print("  problem: search on 'और theory के?' ->", vector_search(question))
standalone = rewrite(history, question)
print("  rewritten:", standalone)

# solution for the 'code disappeared' bug: search BOTH queries and fuse them
def multi_search(queries, k=50, allowed=None):
    lists = []
    for qq in queries:
        lists += [keyword_search(qq, k, allowed), vector_search(qq, k, allowed)]
    return rrf(*lists)

print("  original + rewritten ->", multi_search([question, standalone])[:4])
# multi-query = ask the LLM for 3 versions (e.g. an English one for a Hinglish
# question) and pass all of them to multi_search(). Each rewrite is one extra LLM call.


# =============================================================================
# 6. GROUNDING WITH CITATIONS + A CHECK IN CODE
# =============================================================================
print("\n=== 6. Grounded answer with citations ===")

def build_prompt(question, ids):
    sources = "\n".join(f"[{n}] {CHUNKS[i - 1]['text']}" for n, i in enumerate(ids, start=1))
    return ("Answer ONLY from the sources below. After every sentence write the source "
            "number in square brackets, like [2]. If the answer is not in the sources, "
            "reply exactly: documents में नहीं मिला।\n\n"
            f"Sources:\n{sources}\n\nQuestion: {question}")

CITE = re.compile(r"\[(\d+)\]")

def check_citations(answer, n_sources):
    """problem: the model may add a line from its own memory, or cite [7]
    when only 5 sources were given. solution: verify in code, not in the prompt."""
    sentences = [s for s in re.split(r"(?<=[.?!।])\s+", answer.strip()) if s]
    for s in sentences:
        nums = [int(n) for n in CITE.findall(s)]
        if not nums or any(n < 1 or n > n_sources for n in nums):
            return False
    return True

bad = "Practical के 40 अंक हैं [1]। Practical exam 15 February को है।"   # 2nd line uncited
bad2 = "Practical के 40 अंक हैं [7]।"                                     # source 7 not given
print("  uncited line  ->", check_citations(bad, 5))    # False
print("  wrong source  ->", check_citations(bad2, 5))   # False

def grounded_answer(question, ids):
    answer = llm(build_prompt(question, ids))
    if not check_citations(answer, len(ids)):
        answer = llm(build_prompt(question, ids))          # one retry
        if not check_citations(answer, len(ids)):
            return "documents में नहीं मिला।", []
    used = sorted({int(n) for n in CITE.findall(answer)})
    sources = [(CHUNKS[ids[n - 1] - 1]["file"], CHUNKS[ids[n - 1] - 1]["page"]) for n in used]
    return answer, sources                                  # show file + page to the user


# =============================================================================
# 7. THE FULL PIPELINE
# =============================================================================
print("\n=== 7. advanced_rag() ===")

def allowed_ids(role):
    """the same metadata filter for EVERY search path (hidden detail 3)"""
    return {c["id"] for c in CHUNKS if c["role"] == role}

def advanced_rag(question, history=(), role="student"):
    allowed = allowed_ids(role)
    queries = [question] + ([rewrite(history, question)] if history else [])  # 1. rewrite
    candidates = multi_search(queries, k=50, allowed=allowed)                 # 2. hybrid + RRF
    top5 = rerank(queries[-1], candidates, top=5)                             # 3. rerank
    return grounded_answer(queries[-1], top5)                                 # 4. cite + check

print("  ", advanced_rag("और theory के?", history))
# Cost: rewrite = 1 extra LLM call; reranking 50 pairs = a few ms on GPU,
# a few hundred ms on CPU. Adopt in this order: hybrid -> rerank -> rewriting.


# =============================================================================
# 8. HIDDEN DETAILS
# =============================================================================
print("\n=== 8. Hidden details ===")

# 1) Python's \w does not count Hindi matras as letters: 'अंक' falls apart
print("  \\w+     :", re.findall(r"\w+", "कुल अंक होंगे"))      # ['क', 'ल', 'अ', 'क', 'ह', 'ग']
print("  TOKEN   :", tokenize("कुल अंक होंगे"))                  # ['कुल', 'अंक', 'होंगे']

# 2) ms-marco-MiniLM is trained on English. For Hindi chunks:
#    CrossEncoder("BAAI/bge-reranker-v2-m3")       # multilingual reranker

# 3) a filter on only ONE search path leaks data
leak = rrf(keyword_search("answer key class 10 practical"),
           vector_search("answer key class 10 practical", allowed=allowed_ids("student")))
print("  filter on vector path only -> answer key (id 6) in results:", 6 in leak)
safe = multi_search(["answer key class 10 practical"], allowed=allowed_ids("student"))
print("  filter on every path       -> answer key (id 6) in results:", 6 in safe)
