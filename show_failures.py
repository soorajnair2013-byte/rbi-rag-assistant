import csv
from collections import Counter

with open("eval/answer_results.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

ans = [r for r in rows if r["set"] != "out_of_scope"]
scope = [r for r in rows if r["set"] == "out_of_scope"]
answered = [r for r in ans if r["verdict"] != "refused"]

print("answerable:", len(ans), dict(Counter(r["verdict"] for r in ans)))
print("out-of-scope:", dict(Counter(r["verdict"] for r in scope)))
print("citation rate:", sum(r["cited"] == "True" for r in answered), "of", len(answered), "answered")
print()

for r in ans:
    if r["verdict"] != "correct":
        print(f"[{r['verdict']}] ({r['set']}) {r['question']}")
        print("   expected:", r["expected"])
        print("   got     :", r["model_answer"][:300])
        print("   judge   :", r["reason"])
        print()