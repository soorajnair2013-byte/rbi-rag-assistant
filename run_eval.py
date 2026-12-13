import json

from src.retrieve import retrieve

with open("eval/questions.json", encoding="utf-8") as f:
    QUESTIONS = json.load(f)


def rank_of(item, rerank):
    results = retrieve(item["q"], k=10, rerank=rerank)
    for i, r in enumerate(results, start=1):
        if r["source"] == item["source"] and r["page_start"] <= item["page"] <= r["page_end"]:
            return i
    return None


def summary(ranks):
    n = len(ranks)
    out = {f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n for k in (1, 3, 5, 10)}
    out["MRR"] = sum(1 / r for r in ranks if r) / n
    return out


rows = [(item, rank_of(item, False), rank_of(item, True)) for item in QUESTIONS]

print(f"{'set':4} {'base':>5} {'rerank':>6}  question")
for item, b, r in rows:
    flag = "" if (r and r <= 3) else "   <-- check"
    print(f"{item['set']:4} {str(b or '>10'):>5} {str(r or '>10'):>6}  {item['q'][:70]}{flag}")

for label, subset in (("dev (seen while building)", "dev"), ("new (held-out)", "new"), ("sibling-doc test", "sib"), ("own questions (large PDFs)", "own"), ("all", None)):
    sel = [x for x in rows if subset is None or x[0]["set"] == subset]
    sb = summary([x[1] for x in sel])
    sr = summary([x[2] for x in sel])
    print(f"\n{label}: n={len(sel)}")
    print(f"{'metric':8} {'base':>6} {'rerank':>7}")
    for key in sb:
        print(f"{key:8} {sb[key]:>6.2f} {sr[key]:>7.2f}")