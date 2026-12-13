import csv
import json
import re
import sys
import time

from src.generate import answer, call_llm

PAUSE = 4  # seconds between calls, to stay inside free-tier limits

OUT_OF_SCOPE = [
    "What is the current repo rate?",
    "Who is the current Governor of the RBI?",
    "What is the penalty for not filing income tax returns?",
    "What is the minimum balance requirement for an SBI savings account?",
    "How do I apply for a home loan from HDFC Bank?",
]

JUDGE_SYSTEM = (
    "You are a strict grader. Reply with JSON only, no other text: "
    '{"verdict": "correct" | "partial" | "incorrect", "reason": "one short sentence"}'
)


def with_retry(fn, *args, tries=4):
    for t in range(tries):
        try:
            return fn(*args)
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                print(f"   rate limited, waiting {20 * (t + 1)}s...")
                time.sleep(20 * (t + 1))
            else:
                raise
    raise RuntimeError("Rate limited too many times. Try again later or run fewer questions.")


def is_refusal(text: str) -> bool:
    t = text.lower().replace("\u2019", "'")
    return "couldn't find this" in t


def judge(question: str, expected: str, got: str):
    user = (
        f"Question: {question}\nExpected answer: {expected}\nModel answer: {got}\n\n"
        "correct = same facts and numbers as expected; "
        "partial = right but missing a key part; "
        "incorrect = wrong, contradicts the expected answer, or refuses."
    )
    raw = with_retry(call_llm, JUDGE_SYSTEM, user)
    time.sleep(PAUSE)
    try:
        data = json.loads(re.sub(r"```(?:json)?", "", raw).strip())
        return data["verdict"], data.get("reason", "")
    except Exception:
        return "judge_error", raw[:150]


def main():
    with open("eval/questions.json", encoding="utf-8") as f:
        questions = json.load(f)
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg.isdigit():
            questions = questions[: int(arg)]
        else:  # a set name such as "edge", or a phrase that appears in the question
            questions = [q for q in questions if q["set"] == arg or arg.lower() in q["q"].lower()]

    rows = []
    for item in questions:
        out = with_retry(answer, item["q"])
        time.sleep(PAUSE)
        got = out["answer"].strip()
        cited = bool(re.search(r"\[\d+\]", got))
        if is_refusal(got):
            verdict, reason = "refused", ""
        else:
            verdict, reason = judge(item["q"], item["answer"], got)
        rows.append([item["set"], item["q"], item["answer"], got, verdict, reason, cited])
        print(f"{verdict:12} {item['q'][:70]}")

    scope = []
    for q in OUT_OF_SCOPE:
        got = with_retry(answer, q)["answer"].strip()
        time.sleep(PAUSE)
        ok = is_refusal(got)
        scope.append(ok)
        rows.append(["out_of_scope", q, "(should refuse)", got, "correct_refusal" if ok else "HALLUCINATED", "", False])
        print(f"{'refused OK' if ok else 'ANSWERED!':12} {q}")

    with open("eval/answer_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["set", "question", "expected", "model_answer", "verdict", "reason", "cited"])
        w.writerows(rows)

    ans = [r for r in rows if r[0] != "out_of_scope"]
    n = len(ans)
    count = lambda v: sum(1 for r in ans if r[4] == v)
    non_refused = [r for r in ans if r[4] != "refused"]
    print(f"\nAnswerable questions: n={n}")
    for v in ("correct", "partial", "incorrect", "refused", "judge_error"):
        print(f"  {v:12} {count(v):>3}  ({count(v) / n:.0%})")
    if non_refused:
        print(f"  citation rate on answered questions: {sum(r[6] for r in non_refused) / len(non_refused):.0%}")
    print(f"Out-of-scope refused correctly: {sum(scope)}/{len(scope)}")
    print("Saved eval/answer_results.csv")


if __name__ == "__main__":
    main()