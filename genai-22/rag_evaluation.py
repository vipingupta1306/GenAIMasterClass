"""
Evaluating RAG - Gen AI Masterclass Ep 22 (Hindi) - @DecodeWithVipin1306

Every snippet shown in the video, in one runnable file, in the order of the video:
  1. Problem in code: the "3 questions by hand" check, and exact-match comparison
  2. Solution: a golden test set (questions + relevant chunk ids + facts that must appear)
  3. Retrieval metrics: hit rate@k, precision@k, recall@k, reciprocal rank (MRR)
  4. Generation metric 1: faithfulness with an LLM-as-judge (claims checked against context)
  5. Generation metric 2: answer relevance (faithful but off-topic answers)
  6. LLM-as-judge done right: temperature 0, schema (Pydantic), reason before verdict,
     binary questions, a different judge model, and checking the judge against human labels
  7. The eval runner: one table per RAG config, plus a CI gate (assert)
  8. Hidden details: "not in the documents" questions, the worst rows, stale test sets

Run (no API key needed, uses a tiny in-memory corpus and a rule-based stand-in judge):
  pip install openai pydantic numpy
  python rag_evaluation.py

Run with a real LLM judge and real generation:
  export OPENAI_API_KEY="sk-..."   (Windows PowerShell: $env:OPENAI_API_KEY="sk-...")
  python rag_evaluation.py --live

Models: generator gpt-4o-mini, judge gpt-4o (a different, stronger model than the generator).
In your own project, replace retrieve() and generate() with your real RAG (for example
search() and rag() from Ep 19) and keep everything else as it is.
"""

import re
import sys
from statistics import mean

from pydantic import BaseModel

LIVE = "--live" in sys.argv
GEN_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-4o"        # different model from the generator (self-preference bias)

if LIVE:
    from openai import OpenAI
    client = OpenAI()          # reads OPENAI_API_KEY


# =============================================================================
# Toy knowledge base (Rohan's school documents, already chunked as in Ep 20)
# =============================================================================
CHUNKS = {
    "circular-2025-p2-3": "Board circular, 12 November, Science > Practical: "
                          "Science practical के कुल अंक 40 होंगे।",
    "circular-2025-p2-4": "Board circular, 12 November, Science > Theory: "
                          "Science theory के अंक 60 होंगे।",
    "circular-2024-p1-2": "Board circular 2024 (superseded), Science > Practical: "
                          "practical के अंक 30 थे।",
    "datesheet-p1-1":     "Date sheet > Maths: Maths का exam 4 March को सुबह 10 बजे है।",
    "datesheet-p1-2":     "Date sheet > Reporting: exam से 30 minute पहले पहुँचना है।",
    "syllabus-p3-1":      "Syllabus > Science: chapter 1 से 12 तक पूरा syllabus आएगा।",
    "fees-p1-1":          "Fee notice > Exam fee: board exam fee 1500 rupees है।",
}


def words(text):
    """Split into words; the Devanagari range keeps Hindi matras inside the word."""
    return re.findall(r"[\w\u0900-\u097F]+", text)


def retrieve(question, k=5):
    """Stand-in for your vector search: word-overlap score over CHUNKS.
    Returns (ids, context). Replace with your real search()."""
    q = set(words(question.lower()))
    scored = sorted(CHUNKS, key=lambda cid: -len(q & set(words(CHUNKS[cid].lower()))))
    ids = scored[:k]
    context = "\n".join(f"[{i + 1}] {CHUNKS[cid]}" for i, cid in enumerate(ids))
    return ids, context


def generate(question, context):
    """Stand-in for your rag(): in --live mode calls the LLM with the context."""
    if LIVE:
        r = client.chat.completions.create(
            model=GEN_MODEL, temperature=0,
            messages=[{"role": "system", "content":
                       "Answer only from the CONTEXT. If the answer is not there, "
                       "say: documents में नहीं मिला।"},
                      {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"}])
        return r.choices[0].message.content
    # offline: canned answers so the metrics have something to score
    canned = {
        "theory": "Practical के 40 अंक हैं [1] और theory के 70 अंक हैं।",   # 70 = from memory!
        "practical": "Science practical के 40 अंक हैं [1]।",
        "maths": "Science theory के 60 अंक हैं [2]।",                       # faithful but off-topic
        "hostel": "Hostel fee 2000 rupees है।",                             # made up
        "fee": "Board exam fee 1500 rupees है [1]।",
    }
    for key, ans in canned.items():
        if key in question.lower():
            return ans
    return "documents में नहीं मिला।"


# =============================================================================
# 1. PROBLEM IN CODE: the "vibe check" and exact match
# =============================================================================
def vibe_check():
    for q in ["Science practical के कितने marks हैं?", "Board exam fee कितनी है?"]:
        ids, ctx = retrieve(q)
        print(q, "->", generate(q, ctx))           # "looks fine", ship it?  (2 questions prove nothing)

    expected = "Science practical के 40 marks हैं।"
    answer = "Practical में 40 अंक मिलेंगे।"          # also correct
    print("exact match:", answer == expected)        # False -> exact match marks a right answer wrong


# =============================================================================
# 2. SOLUTION: the golden test set
# =============================================================================
golden = [
    {"q": "Science practical के कितने marks हैं?",
     "relevant_ids": {"circular-2025-p2-3"}, "must_say": ["40"]},
    {"q": "Science में practical और theory के कितने marks हैं?",
     "relevant_ids": {"circular-2025-p2-3", "circular-2025-p2-4"}, "must_say": ["40", "60"]},
    {"q": "Maths का exam किस date को है?",
     "relevant_ids": {"datesheet-p1-1"}, "must_say": ["4 March"]},
    {"q": "Board exam fee कितनी है?",
     "relevant_ids": {"fees-p1-1"}, "must_say": ["1500"]},
    # not in the documents: the right answer is "नहीं मिला"
    {"q": "Hostel fee कितनी है?", "relevant_ids": set(), "must_say": []},
]


# =============================================================================
# 3. RETRIEVAL METRICS
# =============================================================================
def retrieval_scores(retrieved_ids, relevant_ids, k=5):
    top = retrieved_ids[:k]
    found = [i for i in top if i in relevant_ids]
    hit = 1.0 if found else 0.0                      # at least one right chunk in top k?
    precision = len(found) / k                       # how much of top k is useful
    recall = len(found) / len(relevant_ids)          # how much of what's needed came back
    rr = next((1 / (rank + 1) for rank, i in enumerate(top) if i in relevant_ids), 0.0)
    return hit, precision, recall, rr


# =============================================================================
# 4 + 6. LLM-AS-JUDGE: schema, temperature 0, reason before verdict
# =============================================================================
class Claim(BaseModel):
    claim: str
    reason: str          # the judge writes WHY first ...
    supported: bool      # ... then the verdict


class Faithfulness(BaseModel):
    claims: list[Claim]


class Relevance(BaseModel):
    reason: str
    answers_question: bool


FAITH_PROMPT = """Split the ANSWER into short factual claims.
For each claim, set supported = true only if the CONTEXT states it.
Do not use your own knowledge.

CONTEXT:
{context}

ANSWER:
{answer}"""

REL_PROMPT = """Does the ANSWER directly answer the QUESTION?
Ignore whether it is true. Only check if it addresses what was asked.

QUESTION: {question}
ANSWER: {answer}"""


def judge(prompt, schema):
    """One judge call: temperature 0 + a Pydantic schema = the same shape every time (Ep 14)."""
    r = client.chat.completions.parse(
        model=JUDGE_MODEL, temperature=0,
        messages=[{"role": "user", "content": prompt}],
        response_format=schema)
    return r.choices[0].message.parsed


# offline stand-in judge: a claim is "supported" if all its numbers appear in the context
def _offline_faith(answer, context):
    parts = [p.strip() for p in re.split(r"\s+और\s+|[।]", answer) if p.strip()]
    claims = []
    for p in parts:
        nums = re.findall(r"\d+", re.sub(r"\[\d+\]", "", p))
        ok = all(n in context for n in nums) if nums else True
        claims.append(Claim(claim=p, reason="numbers checked against context", supported=ok))
    return Faithfulness(claims=claims)


def _offline_rel(question, answer):
    q = set(words(question.lower())) - {"के", "का", "की", "है", "हैं", "कितने", "कितनी", "किस", "को"}
    a = set(words(answer.lower()))
    ok = bool(q & a) or "नहीं मिला" in answer
    return Relevance(reason="topic words overlap", answers_question=ok)


def faithfulness(answer, context):
    v = judge(FAITH_PROMPT.format(context=context, answer=answer), Faithfulness) if LIVE \
        else _offline_faith(answer, context)
    if not v.claims:
        return 1.0
    return sum(c.supported for c in v.claims) / len(v.claims)


def relevance(question, answer):
    v = judge(REL_PROMPT.format(question=question, answer=answer), Relevance) if LIVE \
        else _offline_rel(question, answer)
    return 1.0 if v.answers_question else 0.0


def judge_agreement(human_labels, judge_labels):
    """Check the judge before trusting it: label ~30 answers by hand, compare."""
    return sum(h == j for h, j in zip(human_labels, judge_labels)) / len(human_labels)


# =============================================================================
# 7. THE EVAL RUNNER + CI GATE
# =============================================================================
def evaluate(k=5, show_worst=3):
    rows = []
    for item in golden:
        ids, context = retrieve(item["q"], k)
        answer = generate(item["q"], context)
        row = {"q": item["q"], "answer": answer}
        if item["relevant_ids"]:
            row["hit"], row["precision"], row["recall"], row["rr"] = \
                retrieval_scores(ids, item["relevant_ids"], k)
            row["faith"] = faithfulness(answer, context)
            row["relevant"] = relevance(item["q"], answer)
        else:
            # 8. hidden detail: not-in-docs questions are scored on refusing
            row["refused"] = 1.0 if "नहीं मिला" in answer else 0.0
        rows.append(row)

    metrics = ["hit", "precision", "recall", "rr", "faith", "relevant", "refused"]
    scores = {m: mean(r[m] for r in rows if m in r) for m in metrics if any(m in r for r in rows)}

    # 8. hidden detail: averages hide failures, read the worst rows
    worst = sorted(rows, key=lambda r: min(r.get("faith", 1), r.get("relevant", 1),
                                           r.get("refused", 1)))[:show_worst]
    return scores, rows, worst


if __name__ == "__main__":
    print("=== 1. vibe check (problem) ===")
    vibe_check()

    print("\n=== 3. retrieval metrics on the slide example ===")
    print(retrieval_scores(["X", "A", "Y", "Z", "W"], {"A", "B"}))   # (1.0, 0.2, 0.5, 0.5)

    print("\n=== 4. faithfulness on the slide example ===")
    ctx = CHUNKS["circular-2025-p2-3"]
    print(faithfulness("Practical के 40 अंक हैं [1] और theory के 70 अंक हैं।", ctx))  # 0.5

    print("\n=== 6. judge vs human ===")
    print(judge_agreement([1, 1, 0, 1, 0, 1, 1, 1, 0, 1], [1, 1, 0, 1, 1, 1, 1, 1, 0, 1]))  # 0.9

    print("\n=== 7. eval report ===")
    scores, rows, worst = evaluate()
    for m, v in scores.items():
        print(f"{m:10s} {v:.2f}")
    print("\nworst rows:")
    for r in worst:
        print(" ", r["q"], "->", r["answer"])

    try:
        assert scores["faith"] >= 0.90, f"faithfulness dropped: {scores['faith']:.2f}"
        print("\nCI gate: PASS")
    except AssertionError as e:
        print("\nCI gate: FAIL ->", e)     # in CI you would let it raise and block the deploy
