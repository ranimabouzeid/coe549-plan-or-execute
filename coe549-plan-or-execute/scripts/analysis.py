"""Recompute all results of the project from the per-problem logs.

Usage:  python scripts/analysis.py results [--flags flagged_ids.json]

Without --flags, the plans flagged for leakage are recomputed from the plan logs.

Prints accuracies, the role costs D_plan and D_exec, the interaction I, the decomposition
gains G_FP and G_Q, the gap change S and the plan benefit B, each with a 95% paired-bootstrap
interval (10,000 resamples of the problems, seed 0), plus exact McNemar tests and the
sensitivity subsets (without pilot problems, flagged plans or cut-off answers), two stricter
answer-scoring rules (strict and intermediate), and the Stage 1 4-bit
gap from the Colab logs in results/runs_colab.
"""
import argparse
import json
import os
import re

import numpy as np
from scipy.stats import binomtest

RUNS = {"dfp": "main_dir_fp", "dq": "main_dir_q", "ff": "main_exec_fp_fp",
        "qf": "main_exec_q_fp", "fq": "main_exec_fp_q", "qq": "main_exec_q_q"}
NAMES = {"dfp": "Direct, FP16", "dq": "Direct, 3-bit", "ff": "FP16 -> FP16",
         "qf": "3-bit -> FP16", "fq": "FP16 -> 3-bit", "qq": "3-bit -> 3-bit"}


def load(res, name):
    with open(os.path.join(res, "runs", name + ".jsonl")) as f:
        return {r["id"]: r for r in map(json.loads, f)}


def derive(a):
    d_plan, d_exec = a["ff"] - a["qf"], a["ff"] - a["fq"]
    return {"D_plan": d_plan, "D_exec": d_exec, "D_exec - D_plan": d_exec - d_plan,
            "I": (a["ff"] - a["qq"]) - d_plan - d_exec,
            "G_FP": a["ff"] - a["dfp"], "G_Q": a["qq"] - a["dq"],
            "S": (a["qq"] - a["dq"]) - (a["ff"] - a["dfp"]), "B": a["fq"] - a["dq"]}


def summarize(C, idx, label):
    b = np.random.default_rng(0).integers(0, len(idx), (10_000, len(idx)))
    acc = {k: 100 * v[idx].mean() for k, v in C.items()}
    boot = {k: 100 * v[idx][b].mean(axis=1) for k, v in C.items()}
    print(f"\n== {label} (n = {len(idx)})")
    for k in RUNS:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        print(f"  A {NAMES[k]:<16} {acc[k]:6.2f}  [{lo:6.2f}, {hi:6.2f}]")
    pt, dr = derive(acc), derive(boot)
    for k in pt:
        lo, hi = np.percentile(dr[k], [2.5, 97.5])
        print(f"  {k:<16} {pt[k]:+7.2f}  [{lo:+6.2f}, {hi:+6.2f}]")


def mcnemar(C, a, b):
    lost = int(((C[a] == 1) & (C[b] == 0)).sum())
    gained = int(((C[a] == 0) & (C[b] == 1)).sum())
    p = binomtest(min(lost, gained), lost + gained, 0.5).pvalue
    print(f"  {NAMES[a]} vs {NAMES[b]}: lost {lost}, gained {gained}, exact McNemar p = {p:.2g}")


def recompute_flags(res):
    """Problems with a flagged plan from either planner, using the rule in flag_plans.py."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "flag_plans", os.path.join(os.path.dirname(os.path.abspath(__file__)), "flag_plans.py"))
    fp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp_mod)
    questions = {p["id"]: p["question"] for p in json.load(open(os.path.join(res, "problems.json")))}
    a = fp_mod.flags(res, "main_plan_fp", questions)
    b = fp_mod.flags(res, "main_plan_q", questions)
    return {i for i in a if a[i] or b[i]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--flags", help="JSON list of problem ids with a flagged plan; if omitted, "
                    "the flags are recomputed from the plan logs with flag_plans.py")
    args = ap.parse_args()
    R = {k: load(args.results, v) for k, v in RUNS.items()}
    ids = np.array(sorted(R["ff"]))
    C = {k: np.array([R[k][i]["correct"] for i in ids], float) for k in RUNS}
    T = {k: np.array([R[k][i]["truncated"] for i in ids]) for k in RUNS}
    full = np.arange(len(ids))
    summarize(C, full, "All problems")
    print("\n== Exact McNemar tests")
    for a, b in [("ff", "qf"), ("ff", "fq"), ("dfp", "ff"), ("dq", "qq"), ("dq", "fq")]:
        mcnemar(C, a, b)
    pilot = set(json.load(open(os.path.join(args.results, "pilot_ids.json"))))
    summarize(C, np.flatnonzero([i not in pilot for i in ids]), "Without pilot problems")
    if args.flags:
        flagged, source = set(json.load(open(args.flags))), args.flags
    else:
        flagged, source = recompute_flags(args.results), "recomputed from the plan logs"
    print(f"\n(flagged plans: {len(flagged)} problems, {source})")
    summarize(C, np.flatnonzero([i not in flagged for i in ids]), "Without flagged plans")
    any_cut = np.zeros(len(ids), bool)
    for t in T.values():
        any_cut |= t
    summarize(C, np.flatnonzero(~any_cut), "Without cut-offs in any condition")
    details(args.results, C, T, ids)
    strict = {k: np.array([R[k][i]["correct"] and R[k][i]["extracted_by"] != "last_number" for i in ids], float)
              for k in RUNS}
    print("\n== Stricter scoring: answers found only by the last-number rule count as wrong")
    for k in RUNS:
        v = [R[k][i] for i in ids]
        print(f"  {NAMES[k]:<16} last-number rule supplies {100 * np.mean([x['extracted_by'] == 'last_number' for x in v]):4.1f}%"
              f" of answers")
    summarize(strict, full, "Stricter scoring, all problems")
    # Intermediate scoring (Section IV-D5): retain a last-number answer only
    # when generation finished and the last non-empty line states an answer.
    def explicit_final(r):
        lines = [line.strip() for line in r["output"].splitlines() if line.strip()]
        return (not r["truncated"] and bool(lines)
                and any(word in lines[-1].lower() for word in ("answer", "final")))

    intermediate = {k: np.array([R[k][i]["correct"] and
                                 (R[k][i]["extracted_by"] != "last_number" or explicit_final(R[k][i]))
                                 for i in ids], float) for k in RUNS}
    print("\n== Intermediate scoring: last-number answers require a finished, explicit final line")
    for k in RUNS:
        finished = [R[k][i] for i in ids if R[k][i]["extracted_by"] == "last_number"
                    and not R[k][i]["truncated"]]
        print(f"  {NAMES[k]:<16} explicit final lines: {sum(explicit_final(r) for r in finished)}/{len(finished)}"
              " finished last-number answers")
    summarize(intermediate, full, "Intermediate scoring, all problems")
    stage1(args.results)
