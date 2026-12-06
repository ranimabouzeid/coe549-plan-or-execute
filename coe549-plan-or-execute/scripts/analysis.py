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


def stage1(res):
    """Stage 1: FP16 against 4-bit GPTQ (groups of 128), direct answers, from the Colab logs."""
    d = os.path.join(res, "runs_colab")
    if not os.path.exists(os.path.join(d, "check_dir_q4.jsonl")):
        return
    with open(os.path.join(d, "check_dir_fp.jsonl")) as f:
        a = {r["id"]: r for r in map(json.loads, f)}
    with open(os.path.join(d, "check_dir_q4.jsonl")) as f:
        b = {r["id"]: r for r in map(json.loads, f)}
    ids = sorted(set(a) & set(b))
    fa = np.array([a[i]["correct"] for i in ids], float)
    fb = np.array([b[i]["correct"] for i in ids], float)
    diff = 100 * (fa - fb)
    bs = np.random.default_rng(0).integers(0, len(ids), (10_000, len(ids)))
    lo, hi = np.percentile(diff[bs].mean(axis=1), [2.5, 97.5])
    lost, gained = int(((fa == 1) & (fb == 0)).sum()), int(((fa == 0) & (fb == 1)).sum())
    p = binomtest(min(lost, gained), lost + gained, 0.5).pvalue
    print(f"\n== Stage 1 (n = {len(ids)}): FP16 {100 * fa.mean():.2f}%, 4-bit {100 * fb.mean():.2f}%, "
          f"gap {diff.mean():.2f} points [{lo:.2f}, {hi:.2f}]; lost {lost}, gained {gained}, exact McNemar p = {p:.2g}")


STEP = re.compile(r"(?im)^\s*[#*\s]*(?:step\s*)?\d+\s*[.):]")
PASSES = ["main_dir_fp", "main_dir_q", "main_plan_fp", "main_plan_q",
          "main_exec_fp_fp", "main_exec_q_fp", "main_exec_fp_q", "main_exec_q_q"]


def details(res, C, T, ids):
    """Per-pass statistics, plan statistics, overlap, cut-off and batch-noise counts."""
    rows = {n: load(res, n) for n in PASSES}
    probs = {p["id"]: p for p in json.load(open(os.path.join(res, "problems.json")))}
    print("\n== Per pass: cut-off %, mean tokens, GPU hours, s/problem, extraction rule")
    for n, r in rows.items():
        v = list(r.values())
        rule = {k: sum(x["extracted_by"] == k for x in v) for k in ("hash", "boxed", "last_number")}
        print(f"  {n:<17} cut {100 * np.mean([x['truncated'] for x in v]):5.1f}%  tokens {np.mean([x['tokens'] for x in v]):5.0f}"
              f"  {sum(x['secs'] for x in v) / 3600:4.2f} h  {np.mean([x['secs'] for x in v]):4.2f} s  {rule}")
    print("\n== Plans")
    for n in ("main_plan_fp", "main_plan_q"):
        v = rows[n]
        steps = [len(STEP.findall(x["output"])) for x in v.values()]
        gold = sum(x["pred"] is not None and abs(x["pred"] - probs[i]["gold"]) < 1e-9 for i, x in v.items())
        print(f"  {n:<13} mean steps {np.mean(steps):.1f}, over 6 steps {sum(s_ > 6 for s_ in steps)}, "
              f"cut off {sum(x['truncated'] for x in v.values())}, last number equals gold {gold}")
    b = np.random.default_rng(0).integers(0, len(ids), (10_000, len(ids)))
    print("\n== Role costs with the other role already 3-bit")
    for label, a_, b_ in [("quantize executor | planner 3-bit", "qf", "qq"), ("quantize planner | executor 3-bit", "fq", "qq")]:
        d = 100 * (C[a_] - C[b_]); lo, hi = np.percentile(d[b].mean(axis=1), [2.5, 97.5])
        print(f"  {label:<35} {d.mean():+.1f}  [{lo:+.1f}, {hi:+.1f}]")
    print("\n== Overlap of problems lost from the FP16 pipeline")
    ok = C["ff"] == 1
    lp, le, lq = ok & (C["qf"] == 0), ok & (C["fq"] == 0), ok & (C["qq"] == 0)
    print(f"  solved by FP16 pipeline {ok.sum()}, lost with 3-bit planner {lp.sum()}, with 3-bit executor {le.sum()}, "
          f"in both {(lp & le).sum()} (independent: {lp.sum() * le.sum() / ok.sum():.0f}), "
          f"only when both are 3-bit {(lq & ~lp & ~le).sum()}")
    print("\n== Cut-offs")
    for label, a_, b_ in [("executor", "ff", "fq"), ("planner", "ff", "qf")]:
        lost = (C[a_] == 1) & (C[b_] == 0)
        print(f"  share of problems lost with a 3-bit {label} that were cut off: {100 * T[b_][lost].mean():.1f}%")
    def pair(a_, b_):
        keep = ~(T[a_] | T[b_])
        return 100 * (C[a_][keep] - C[b_][keep]).mean(), keep.sum()
    (de, ne), (dp, np_) = pair("ff", "fq"), pair("ff", "qf")
    print(f"  per comparison: D_exec {de:.1f} (n = {ne}), D_plan {dp:.1f} (n = {np_}), difference {de - dp:.1f}")
    for k in RUNS:
        print(f"  {NAMES[k]:<16} correct among cut-off answers: {100 * C[k][T[k]].mean():4.1f}% of {T[k].sum()}")
    done = np.array([not rows["main_plan_q"][i]["truncated"] for i in ids])
    print(f"  FP16 executor on the {done.sum()} problems with a finished 3-bit plan: "
          f"{100 * C['qf'][done].mean():.1f}% with 3-bit plans, {100 * C['ff'][done].mean():.1f}% with FP16 plans")
    print("\n== Batch noise: pilot problems answered again inside the main runs")
    for pilot_run, main_run in [("pilot_dir_fp", "main_dir_fp"), ("pilot_dir_q3g64", "main_dir_q")]:
        pr, mr = load(res, pilot_run), rows[main_run]
        print(f"  {main_run}: correctness changed on {sum(pr[i]['correct'] != mr[i]['correct'] for i in pr)} of {len(pr)}")
    cand = [int(i) for k, i in enumerate(ids) if C["ff"][k] == 1 and C["qf"][k] == 0
            and not (T["ff"][k] or T["qf"][k] or rows["main_plan_fp"][i]["truncated"] or rows["main_plan_q"][i]["truncated"])]
    import random
    sample = sorted(random.Random(0).sample(cand, 14))
    print(f"\n== Hand comparison of plans: {len(cand)} candidates; seed-0 sample of 14: {sample}")
    print("   labels in results/plan_hand_check.json")


if __name__ == "__main__":
    main()
