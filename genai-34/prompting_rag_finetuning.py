"""
Gen AI Masterclass Ep 34 (Hindi) · Prompting vs RAG vs fine-tuning
Every snippet from the video, in video order: PROBLEM first, then SOLUTION.

Rohan's doubt-solving app gets three requests: (1) answers in a short, set format,
(2) answers from the coaching centre's own notices, which change every week,
(3) a smaller monthly bill. A teammate says "fine-tune one model on everything".
This file tests that idea and builds the decision framework:
    behaviour  -> prompting first, fine-tuning if prompting is not enough
    knowledge  -> RAG (retrieval), never "teach the facts by fine-tuning"
    cost       -> count tokens x requests x price, then decide

Runs offline, no API key, no GPU. Only dependency: NumPy (pip install numpy).
HONEST NOTE: there is no real LLM in this file. `simulated_llm` and
`simulated_finetuned_llm` are small scripted stand-ins so the file runs anywhere;
they show the BEHAVIOUR of each approach, not real model quality. Retrieval
(cosine similarity), timings, token counts and cost maths are real computations.
All prices are ILLUSTRATIVE placeholders: check your provider's pricing page.
A real API version (OpenAI Python client) is at the end, commented out, untested.
"""
import hashlib
import json
import math
import re
import time
import numpy as np

rng = np.random.default_rng(0)


def approx_tokens(text):
    """Rough token count: about 4 characters per token for English (a rule of thumb, not a tokenizer)."""
    return math.ceil(len(text) / 4)


# Rohan's coaching centre notices: private data, changes every week.
# No public model was trained on this, whatever its knowledge cutoff.
NOTICES = {
    "N1": "Batch B physics mock test on 12 January at 10 am, chapters 1 to 5.",
    "N2": "Fee payment last date for the January term is 5 January.",
    "N3": "Saturday doubt class moved to 6 pm from this week.",
    "N4": "Chemistry batch A extra class on Sunday at 9 am.",
}


def simulated_llm(messages):
    """Scripted stand-in for a chat model (NOT a real LLM).
    - With format rules in the system prompt, it follows them.
    - With retrieved context in the prompt, it answers from it and cites the source.
    - Asked about private notices WITHOUT context, it guesses confidently (a hallucination)."""
    system = " ".join(m["content"] for m in messages if m["role"] == "system")
    user = messages[-1]["content"]
    formatted = "FORMAT:" in system
    ctx = re.findall(r"\[(N\d)\] ([^\n]+)", user)
    if "mock test" in user.lower():
        if ctx:
            src, text = ctx[0]
            date = re.search(r"\d+ January", text).group(0)
            body = f"Batch B ka physics mock test {date} ko hai. [source: {src}]"
        else:
            body = "Batch B ka physics mock test 8 January ko hai."   # sounds sure, is invented
        return f"1. Notice check kiya.\nAnswer: {body}" if formatted else body
    if formatted:
        return ("1. Area = 1/2 x base x height\n2. 1/2 x 6 x 4 = 12\n"
                "Answer: 12 square cm")
    return ("Great question! The area of a triangle is a fundamental concept in geometry. "
            "To find it, we use the formula one half times base times height. In your case "
            "the base is 6 cm and the height is 4 cm, so we multiply them, which gives 24, "
            "and then take half of that, which is 12. Therefore the area is 12 square "
            "centimetres. Let me know if you would like to explore more geometry topics!")


def follows_format(reply):
    """Rohan's format: at most 3 numbered steps, then a final 'Answer:' line, under 60 words."""
    lines = reply.strip().split("\n")
    steps = [l for l in lines[:-1] if re.match(r"\d+\. ", l)]
    return lines[-1].startswith("Answer:") and len(steps) == len(lines) - 1 <= 3 \
        and len(reply.split()) < 60


DOUBT = "Triangle ka base 6 cm aur height 4 cm hai, area kitna hoga?"

# --------------------------------------------------------------------------
# S1 · Opening: what the research says about fine-tuning NEW facts
# --------------------------------------------------------------------------
# Gekhman et al. (Google Research + Technion), "Does Fine-Tuning LLMs on New Knowledge
# Encourage Hallucinations?", EMNLP 2024, arXiv 2405.05904:
#   - fine-tuning examples with NEW knowledge are learned significantly slower
#     than examples consistent with what the model already knows;
#   - as the new-knowledge examples are eventually learned, the model's tendency
#     to hallucinate (w.r.t. its pre-existing knowledge) increases linearly.
# Ovadia et al. (Microsoft), "Fine-Tuning or Retrieval? Comparing Knowledge Injection
# in LLMs", EMNLP 2024, arXiv 2312.05934: RAG consistently outperformed unsupervised
# fine-tuning, both for knowledge seen in training and for entirely new knowledge.
print("S1  new facts via fine-tuning: learned slower + more hallucination (arXiv 2405.05904)")
print("    RAG beat unsupervised fine-tuning for knowledge injection (arXiv 2312.05934)")

# --------------------------------------------------------------------------
# S3 · Problem: three requests, one plan ("fine-tune on everything")
# --------------------------------------------------------------------------
requests = {
    "format": "answers in 3 short steps + a final 'Answer:' line",
    "notices": "answer from our own notices (they change every week)",
    "bill": "monthly LLM bill is too high",
}
teammate_plan = {name: "fine-tune" for name in requests}      # one hammer for every nail
for name, plan in teammate_plan.items():
    print(f"S3  {name:8s} -> {plan:10s} ({requests[name]})")

# --------------------------------------------------------------------------
# S5 · Behaviour, step 1: prompting (system prompt + one few-shot example)
# --------------------------------------------------------------------------
# PROBLEM: only the doubt goes in -> a long chatty English answer.
bare = [{"role": "user", "content": DOUBT}]
reply = simulated_llm(bare)
print(f"S5  bare prompt: {len(reply.split())} words, follows format? {follows_format(reply)}")

# SOLUTION: say the format in a system prompt, show one example (few-shot).
SYSTEM = ("You are a tutor for Class 10 students. FORMAT: reply in Hinglish, at most 3 "
          "numbered steps, then one line starting with 'Answer:'. Under 60 words.")
prompted = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "Rectangle 5 cm x 3 cm, area?"},                # few-shot example
    {"role": "assistant", "content": "1. Area = length x breadth\n2. 5 x 3 = 15\nAnswer: 15 square cm"},
    {"role": "user", "content": DOUBT},
]
reply = simulated_llm(prompted)
print(reply)
extra = sum(approx_tokens(m["content"]) for m in prompted[:-1])
print(f"S5  prompted: {len(reply.split())} words, follows format? {follows_format(reply)}"
      f" | cost: 0 training, ~{extra} extra tokens on EVERY request, change it in seconds")

# --------------------------------------------------------------------------
# S6 · Knowledge: the model does not know private, changing facts
# --------------------------------------------------------------------------
Q = "Batch B ka physics mock test kab hai?"
# PROBLEM 1: no context -> the model guesses (scripted hallucination).
print("S6  no context :", simulated_llm([{"role": "system", "content": SYSTEM},
                                         {"role": "user", "content": Q}]).split("Answer: ")[1])

# PROBLEM 2 (teammate's plan): "fine-tune the notices into the weights".
# Simulation: weights keep a FROZEN copy of what they saw on training day.
frozen_weights = dict(NOTICES)                    # training day: 1 January


def simulated_finetuned_llm(question):
    """Stand-in for a model fine-tuned on the notices: answers only from its frozen copy."""
    hit = max(frozen_weights, key=lambda k: len(set(question.lower().split()) &
                                                 set(frozen_weights[k].lower().split())))
    return re.search(r"\d+ January", frozen_weights[hit]).group(0) + " (from memory, no source)"


print("S6  fine-tuned :", simulated_finetuned_llm(Q))

# --------------------------------------------------------------------------
# S7 · Knowledge solution: RAG (retrieve -> augment -> generate)
# --------------------------------------------------------------------------
DIM = 512


def stable_hash(word):
    """md5-based hash: Python's built-in hash() changes every run, this one does not."""
    return int(hashlib.md5(word.encode()).hexdigest()[:8], 16)


def embed(text):
    """Toy embedding: hashed bag of words, L2-normalised (real apps use an embedding model)."""
    v = np.zeros(DIM)
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        v[stable_hash(w) % DIM] += 1.0
    return v / (np.linalg.norm(v) + 1e-9)


ids = list(NOTICES)
index = np.stack([embed(NOTICES[i]) for i in ids])               # (4, 512) vector index


def retrieve(question, k=1):
    scores = index @ embed(question)                                # cosine similarity
    best = np.argsort(-scores)[:k]
    return [(ids[b], round(float(scores[b]), 3)) for b in best]


top = retrieve(Q)
context = "\n".join(f"[{i}] {NOTICES[i]}" for i, _ in top)
rag_msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nAnswer only from the context, cite the source.\nQuestion: {Q}"}]
print("S7  retrieved  :", top)
print("S7  RAG answer :", simulated_llm(rag_msgs).split("Answer: ")[1])

# --------------------------------------------------------------------------
# S8 · Freshness: the notice changes. Who knows the new date?
# --------------------------------------------------------------------------
NOTICES["N1"] = "Batch B physics mock test postponed to 19 January at 10 am, chapters 1 to 5."

t0 = time.perf_counter()
index[ids.index("N1")] = embed(NOTICES["N1"])                     # RAG: re-embed ONE notice
reindex_ms = (time.perf_counter() - t0) * 1000

top = retrieve(Q)
context = "\n".join(f"[{i}] {NOTICES[i]}" for i, _ in top)
rag_msgs[-1]["content"] = f"Context:\n{context}\n\nAnswer only from the context, cite the source.\nQuestion: {Q}"
print(f"S8  RAG        : {simulated_llm(rag_msgs).split('Answer: ')[1]}  (re-index {reindex_ms:.2f} ms)")
print(f"S8  fine-tuned : {simulated_finetuned_llm(Q)}  <- stale until the next training job")

notices_per_year = 52                                              # one change a week
print(f"S8  weekly changes -> {notices_per_year} fine-tuning jobs a year (+ eval each time) "
      f"vs {notices_per_year} one-notice re-index calls")

# --------------------------------------------------------------------------
# S9 · Cost: the prompt keeps growing, and you pay for it on every request
# --------------------------------------------------------------------------
# All sizes and prices below are ILLUSTRATIVE. Plug in your own numbers.
REQ_PER_MONTH = 300_000
OUT_TOK = 250                                                     # answer length


def monthly_cost(in_tok, price_in, price_out, req=REQ_PER_MONTH):
    """USD per month; prices are USD per 1 million tokens."""
    return req * (in_tok * price_in + OUT_TOK * price_out) / 1e6


# PROBLEM: 40 rules (1,200 tokens) + 10 few-shot examples (2,400) + doubt (100) + notices (500)
big_prompt = 1_200 + 2_400 + 100 + 500
cost_a = monthly_cost(big_prompt, price_in=2.00, price_out=8.00)  # large general model
print(f"S9  prompting, large model : {big_prompt:,} input tokens/request -> ${cost_a:,.0f}/month")

# SOLUTION (only if it passes your eval): fine-tune the BEHAVIOUR into a smaller model,
# keep RAG for the notices. The rules and examples are now in the weights.
small_prompt = 100 + 100 + 500
cost_b = monthly_cost(small_prompt, price_in=0.60, price_out=2.40)  # fine-tuned small model
# (fine-tuned models are often priced ABOVE the same base model; these are placeholders)
train_tokens = 1_000 * 800 * 3                                    # 1,000 examples x 800 tokens x 3 epochs
train_cost = train_tokens * 5.00 / 1e6                            # one-time training price
print(f"S9  fine-tuned small + RAG : {small_prompt:,} input tokens/request -> ${cost_b:,.0f}/month"
      f" + ${train_cost:,.0f} per training run")
print(f"S9  input tokens {big_prompt / small_prompt:.1f}x fewer | saving ${cost_a - cost_b:,.0f}/month")
# Be fair: two things changed. Split the saving into "shorter prompt" and "smaller model".
cost_short_large = monthly_cost(small_prompt, price_in=2.00, price_out=8.00)
print(f"S9  of that: shorter prompt ${cost_a - cost_short_large:,.0f} + smaller model ${cost_short_large - cost_b:,.0f}"
      " (only valid if the small fine-tuned model passes the same eval)")

for req in (1_000, 30_000, 300_000):                               # volume decides
    a = monthly_cost(big_prompt, 2.00, 8.00, req)
    b = monthly_cost(small_prompt, 0.60, 2.40, req)
    print(f"S9  {req:>7,} req/month: prompting ${a:>8,.2f} | fine-tuned ${b:>7,.2f} | saving ${a - b:>8,.2f}")
hours = 1_000 * 2 / 60                                            # 2 minutes to write/check each example
print(f"S9  hidden cost: 1,000 checked examples x 2 min = {hours:.0f} hours of human work, every new behaviour")

# --------------------------------------------------------------------------
# S10 · Fine-tuning done right: behaviour examples (not facts) + a held-out eval set
# --------------------------------------------------------------------------
examples = []
for n in range(1_000):                                            # synthetic stand-ins for approved replies
    v = 3 + n % 9                                                 # (real data: replies your teachers approved)
    shape = ("square", "circle", "rectangle")[n % 3]
    if shape == "square":
        q, steps, ans = f"square ki side {v} cm, area?", f"1. Area = side x side\n2. {v} x {v} = {v * v}", f"{v * v}"
    elif shape == "circle":
        q, steps, ans = f"circle ka radius {v} cm, area? (pi = 3.14)", \
            f"1. Area = pi x r x r\n2. 3.14 x {v} x {v} = {3.14 * v * v:g}", f"{3.14 * v * v:g}"
    else:
        q, steps, ans = f"rectangle {v} cm x 3 cm, area?", f"1. Area = length x breadth\n2. {v} x 3 = {3 * v}", f"{3 * v}"
    examples.append({"messages": [
        {"role": "system", "content": "Class 10 tutor."},          # short system prompt: format lives in the weights
        {"role": "user", "content": q},
        {"role": "assistant", "content": f"{steps}\nAnswer: {ans} square cm"},
    ]})
rng.shuffle(examples)
train, evalset = examples[:900], examples[900:]                   # never train on the eval set
with open("train.jsonl", "w", encoding="utf-8") as f:              # chat-format JSONL, one example per line
    for ex in train:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")
leaks_facts = any(re.search(r"\d+ January", json.dumps(ex)) for ex in examples)
bad = sum(not follows_format(ex["messages"][-1]["content"]) for ex in examples)   # check the data itself
print(f"S10 train {len(train)} | eval {len(evalset)} | replies breaking the format: {bad}"
      f" | notice dates inside training data? {leaks_facts}")
print("S10 first line of train.jsonl:", json.dumps(train[0], ensure_ascii=False)[:90] + "...")

# --------------------------------------------------------------------------
# S11 · The decision framework, as code
# --------------------------------------------------------------------------
def choose(need):
    """Order matters: cheapest, fastest-to-change option first."""
    if need["gap"] == "knowledge":                     # facts: private, fresh, need a source
        return "RAG"                                   # (+ a prompt that says 'answer only from context')
    if need["prompt_passes_eval"] and not need["prompt_too_costly"]:
        return "prompting"
    if need["examples"] >= 100:                        # behaviour still failing, or too costly at scale
        return "fine-tune (behaviour) + keep RAG for facts"
    return "better prompt + collect examples first"


cases = {
    "format":  {"gap": "behaviour", "prompt_passes_eval": True,  "prompt_too_costly": False, "examples": 0},
    "notices": {"gap": "knowledge", "prompt_passes_eval": False, "prompt_too_costly": False, "examples": 0},
    "bill":    {"gap": "behaviour", "prompt_passes_eval": True,  "prompt_too_costly": True,  "examples": 1_000},
}
for name, need in cases.items():
    print(f"S11 {name:8s} teammate: {teammate_plan[name]:10s} | framework: {choose(need)}")

# --------------------------------------------------------------------------
# Quiz checks (answers in the pinned comment)
# --------------------------------------------------------------------------
q1 = 2_000 * 100_000 * 0.50 / 1e6                                 # 2,000-token prompt, 100k req, $0.50 per 1M
q2 = choose({"gap": "knowledge", "prompt_passes_eval": False, "prompt_too_costly": False, "examples": 0})
q3 = choose({"gap": "behaviour", "prompt_passes_eval": False, "prompt_too_costly": False, "examples": 2_000})
print(f"Quiz 1: ${q1:.0f}/month | Quiz 2 (daily timetable): {q2} | Quiz 3 (brand tone, 2,000 replies): {q3}")

# --------------------------------------------------------------------------
# Real API version (commented out, NOT tested here: needs an OpenAI API key and costs money)
# --------------------------------------------------------------------------
# from openai import OpenAI
# client = OpenAI()
# # 1) prompting
# r = client.chat.completions.create(model="<a chat model>", messages=prompted)
# # 2) RAG: same call, retrieved notices inside the user message (rag_msgs)
# r = client.chat.completions.create(model="<a chat model>", messages=rag_msgs)
# # 3) fine-tuning: upload the chat-format JSONL, start a job, then call the new model id
# f = client.files.create(file=open("train.jsonl", "rb"), purpose="fine-tune")
# job = client.fine_tuning.jobs.create(training_file=f.id, model="<a fine-tunable model>")
# print(client.fine_tuning.jobs.retrieve(job.id).fine_tuned_model)
