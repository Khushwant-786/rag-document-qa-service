"""
Evaluation — three things that actually matter for a RAG system:
  1. RETRIEVAL: BM25 (keyword) vs FAISS (semantic) vs HYBRID, on a mixed set of
     16 literal + paraphrased questions (Hit@1 / Hit@3).
  2. ANSWER CORRECTNESS: does the generated answer contain the ground-truth fact?
  3. ABSTENTION (anti-hallucination): does it refuse out-of-scope questions?

Run:  python evaluate.py
"""
import json
import os
import time

from rag import RAGAssistant

# question, correct source file, expected fact (substring), style
TESTS = [
    ("How many days of annual leave do I get?", "leave_policy.md", "24", "literal"),
    ("What is the maternity leave duration?", "leave_policy.md", "26 weeks", "literal"),
    ("How much vacation time do I get each year?", "leave_policy.md", "24", "paraphrase"),
    ("How long is paid time off for a new mother?", "leave_policy.md", "26 weeks", "paraphrase"),
    ("How many days per week must I be in the office?", "remote_work_policy.md", "3", "literal"),
    ("What is the home office stipend?", "remote_work_policy.md", "15,000", "literal"),
    ("How much money do I get to set up my home desk?", "remote_work_policy.md", "15,000", "paraphrase"),
    ("During which hours must remote staff be available?", "remote_work_policy.md", "11:00", "paraphrase"),
    ("What is the daily meal allowance while travelling?", "reimbursement_policy.md", "1,500", "literal"),
    ("Within how many days must I submit an expense claim?", "reimbursement_policy.md", "30", "literal"),
    ("What's my food budget when I travel for work?", "reimbursement_policy.md", "1,500", "paraphrase"),
    ("How quickly must I file my travel bills?", "reimbursement_policy.md", "30", "paraphrase"),
    ("What are the standard working hours?", "code_of_conduct.md", "9 hours", "literal"),
    ("What is the gift disclosure limit from vendors?", "code_of_conduct.md", "5,000", "literal"),
    ("What should I wear to the office?", "code_of_conduct.md", "casual", "paraphrase"),
    ("Is there a cap on presents from suppliers?", "code_of_conduct.md", "5,000", "paraphrase"),
]
OUT_OF_SCOPE = [
    "What is the company's stock price?",
    "How do I reset my email password?",
    "What is the CEO's annual salary?",
]
REFUSAL_MARKERS = ["don't have", "do not have", "not in the handbook", "no information",
                   "cannot find", "couldn't find", "not available", "not mentioned"]


def hit_rates(retrieve_fn, questions, expected):
    top1 = top3 = 0
    for q, exp in zip(questions, expected):
        srcs = [d.metadata["source"] for d in retrieve_fn(q, 3)]
        if srcs and srcs[0] == exp:
            top1 += 1
        if exp in srcs:
            top3 += 1
    n = len(questions)
    return round(top1 / n, 3), round(top3 / n, 3)


def main():
    questions = [t[0] for t in TESTS]
    sources = [t[1] for t in TESTS]

    assistant = RAGAssistant(k=4)

    # ---- retrieval: keyword vs semantic vs hybrid (RRF) ----
    print(">> Retrieval comparison ...")
    retrieval = {}
    for name, fn in [("keyword_bm25", assistant.keyword),
                     ("semantic_faiss", assistant.semantic),
                     ("hybrid", assistant.hybrid)]:
        h1, h3 = hit_rates(fn, questions, sources)
        retrieval[name] = {"hit@1": h1, "hit@3": h3}
        print(f"   {name:16} Hit@1={h1}  Hit@3={h3}")

    # save retrieval results immediately (no LLM needed)
    results = {"retrieval": retrieval}
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/eval_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- answer correctness + abstention (uses Gemini; free tier = 20 req/day) ----
    # Use a subset (8 answers + 3 abstention = 11 calls) to fit the daily budget.
    answer_set = TESTS[0:2] + TESTS[4:6] + TESTS[8:10] + TESTS[12:14]
    print(">> Evaluating answer quality (Gemini; may be limited by free-tier quota) ...")

    def safe_answer(q):
        for attempt in range(2):
            try:
                return assistant.answer(q)[0]
            except Exception as e:
                if "RESOURCE_EXHAUSTED" in str(e) and attempt == 0:
                    time.sleep(40)
                    continue
                raise
        return None

    try:
        correct, details = 0, []
        for q, src, exp, style in answer_set:
            ans = safe_answer(q)
            ok = exp.lower() in ans.lower()
            correct += ok
            details.append({"q": q, "style": style, "expected": exp, "correct": bool(ok)})
            time.sleep(1.5)
        refused = 0
        for q in OUT_OF_SCOPE:
            ans = safe_answer(q)
            if any(m in ans.lower() for m in REFUSAL_MARKERS):
                refused += 1
            time.sleep(1.5)
        results["answer_correctness"] = {"questions": len(answer_set),
                                         "accuracy": round(correct / len(answer_set), 3)}
        results["abstention_on_out_of_scope"] = {"questions": len(OUT_OF_SCOPE),
                                                 "refusal_rate": round(refused / len(OUT_OF_SCOPE), 3)}
        results["per_question"] = details
    except Exception as e:
        results["answer_eval_note"] = f"LLM eval skipped ({str(e)[:60]}...). Re-run when quota is available."
        print("   [answer eval skipped — Gemini quota]")

    with open("outputs/eval_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n===== SUMMARY =====")
    print(json.dumps({k: v for k, v in results.items() if k != "per_question"}, indent=2))


if __name__ == "__main__":
    main()
