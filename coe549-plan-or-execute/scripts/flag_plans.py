"""Flag plans that may leak the executor's calculations, from the planner logs.

Usage:  python scripts/flag_plans.py RESULTS_DIR [OUT_JSON]

A plan is flagged when, after step numbers and references such as "step 2" are removed,
it contains a number that does not appear in the problem (digits or number words).
This is the rule of the LEAK-V2 cell of the Kaggle notebook, copied here so that the
flags can be recomputed from new logs instead of reusing results/flagged_main_ids.json.

Reads RESULTS_DIR/problems.json and RESULTS_DIR/runs/main_plan_{fp,q}.jsonl, prints the
flag rate of each planner (and of the pilot plans if their logs are present), and writes
the sorted ids of problems with a flagged plan from either planner to OUT_JSON
(default RESULTS_DIR/flagged_main_ids.json).
"""
import json
import os
import re
import sys

NUM = r"-?\d[\d,]*(?:\.\d+)?"
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
           "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
           "forty": 40, "fifty": 50, "hundred": 100, "thousand": 1000, "dozen": 12, "half": 0.5,
           "twice": 2, "double": 2, "triple": 3, "quarter": 0.25}


def numbers_in_question(q):
    v = {float(x.replace(",", "")) for x in re.findall(NUM, q)}
    return v | {float(n) for w, n in WORDNUM.items() if re.search(r"\b" + w + r"\b", q.lower())}


def strip_numbering(plan):
    plan = re.sub(r"(?im)^\s*[#*\s]*(?:step\s*)?\d+\s*[.):]", "", plan)
    return re.sub(r"(?i)\bsteps?\s*\d+(?:(?:\s*(?:,|and|or|to|through|-|–|&))+\s*(?:steps?\s*)?\d+)*",
                  "", plan)


def leaked_numbers(question, plan):
    found = {float(x.replace(",", "")) for x in re.findall(NUM, strip_numbering(plan))}
    return sorted(found - numbers_in_question(question))


def flags(res, condition, questions):
    path = os.path.join(res, "runs", condition + ".jsonl")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return {r["id"]: bool(leaked_numbers(questions[r["id"]], r["output"])) for r in rows}


def main():
    res = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(res, "flagged_main_ids.json")
    with open(os.path.join(res, "problems.json")) as f:
        questions = {p["id"]: p["question"] for p in json.load(f)}

    for cond in ["pilot_plan2_fp", "pilot_plan2_q", "main_plan_fp", "main_plan_q"]:
        fl = flags(res, cond, questions)
        if fl is not None:
            n = sum(fl.values())
            print(f"{cond:<15} flagged {n:4d} of {len(fl)} ({100 * n / len(fl):.1f}%)")

    fp, q = flags(res, "main_plan_fp", questions), flags(res, "main_plan_q", questions)
    ids = sorted(i for i in fp if fp[i] or q.get(i, False))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(ids, f)
    print(f"problems with a flagged plan from either planner: {len(ids)} -> {out}")


if __name__ == "__main__":
    main()
