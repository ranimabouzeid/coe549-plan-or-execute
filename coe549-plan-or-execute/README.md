# Plan or Execute? Where 3-bit quantization hurts a plan-then-execute LLM pipeline

Code, logs and figures for a COE 549 course project by Ranim AbouZeid. The experiments were run on Google Colab and Kaggle in November 2026.

Qwen2.5-3B-Instruct plays both roles of a plan-then-execute pipeline: a planner writes a numbered plan, and an executor follows it to solve the problem. The planner and the executor each use FP16 or 3-bit GPTQ weights, which gives four pipelines; the same model answering directly at each precision gives two baselines. All six conditions answer the 1,319 problems of the GSM8K test set.

## Main results

| Quantity | Value (95% CI) |
|---|---|
| Cost of quantizing the planner, D_plan | 9.9 points [7.4, 12.5] |
| Cost of quantizing the executor, D_exec | 24.9 points [22.4, 27.6] |
| D_exec − D_plan | 15.0 points [12.1, 17.9] |
| Interaction I | +0.2 points [−3.3, 3.7] |
| Decomposition gain at FP16, G_FP | −4.2 points [−6.4, −2.1] |
| Decomposition gain at 3 bits, G_Q | −4.7 points [−7.6, −1.8] |
| Change in the quantization gap under decomposition, S | −0.5 points [−3.9, 3.0] |
| Benefit of an FP16 plan for the 3-bit executor, B | +5.5 points [2.6, 8.3] |

Quantizing the executor costs about 2.5 times as much accuracy as quantizing the planner, and the two losses combine almost additively. Decomposition lowers accuracy by about 4 points at both precisions, and no change in the quantization gap of about 35 points is detected: S = −0.5 points, with a 95% interval of [−3.9, 3.0] that rules out a narrowing of more than about 3 points.

### Definitions

A(P, E) is the accuracy (%) of the pipeline whose planner has precision P and whose executor has precision E, with P, E ∈ {FP, Q} (FP16 or 3-bit). A_dir(FP) and A_dir(Q) are the accuracies of direct answering. All quantities are in accuracy points, as in Section III of the paper:

| Quantity | Formula | Reading |
|---|---|---|
| D_plan | A(FP, FP) − A(Q, FP) | accuracy lost by quantizing the planner |
| D_exec | A(FP, FP) − A(FP, Q) | accuracy lost by quantizing the executor |
| I | [A(FP, FP) − A(Q, Q)] − D_plan − D_exec | positive: quantizing both roles costs more than the sum of the two single-role costs |
| G_FP, G_Q | A(FP, FP) − A_dir(FP), A(Q, Q) − A_dir(Q) | negative: the pipeline is less accurate than answering directly |
| S | [A_dir(FP) − A_dir(Q)] − [A(FP, FP) − A(Q, Q)] = G_Q − G_FP | positive: decomposition narrows the quantization gap |
| B | A(FP, Q) − A_dir(Q) | gain of the 3-bit executor with an FP16 plan over the 3-bit model answering directly |

`results/results_stage4.json` holds the accuracies and every quantity except B; `scripts/analysis.py` prints all of them, B included.

## Repository layout

```
notebooks/
  stage0_1_colab_clean.ipynb    clean rerun of Stages 0 and 1: smoke test, kernel check, 4-bit reproduction of Li et al. [8] (Colab)
  kaggle_main_runs_clean.ipynb  clean rerun of the 3-bit GPTQ build, the pilot and the eight main passes (Kaggle)
  stage0_1_colab.ipynb          record of the original Colab session, with outputs (does not run top to bottom)
  kaggle_main_runs.ipynb        record of the original Kaggle sessions, with outputs and the earlier pilot steps
results/
  runs/                     one JSONL log per generation pass (smoke, pilot and main runs on Kaggle)
  runs_colab/               smoke test and 4-bit runs on Colab
    answer_reader_v1/       the same outputs scored by the first answer reader, before the \boxed{} rule was added
  results_stage4.json       summary of the main runs, with bootstrap intervals
  frozen_settings.json      settings of the main runs (prompts, limits, decoding); its timestamp, 11 November 2026
                            18:16 UTC, is when the main runs were resumed after a session ended (see below)
  problems.json             the 1,319 GSM8K test problems with gold answers
  pilot_ids.json            the 200 pilot problems
  pilot_plan2_flagged.json  the 50 pilot plans flagged for leakage, with the numbers that triggered each flag
                            (the verdicts of the hand check are not included; see below)
  flagged_main_ids.json     the 236 test problems with a flagged plan from either planner (recomputed by flag_plans.py)
  plan_hand_check.json      14 hand-checked plan pairs with their error labels
  calibration_texts.json    the 128 C4 calibration windows used by GPTQ
  versions_kaggle.json, versions_colab.json   software versions of each environment
scripts/
  analysis.py               reproduces the main results and supporting analyses from the logs
  flag_plans.py             recomputes the leakage flags from the plan logs
  make_design_figures.py    pipeline diagram
  make_sec67_figures.py     decomposition figure and the figure on why the executor is more sensitive
  make_robustness_figure.py robustness figure
  make_rq1_figures.py       accuracy, role-cost and overlap figures
figures/                    the generated figures
```

Each line of a log file is one problem, with the fields `id`, `condition`, `gold`, `pred`, `extracted_by` (`hash` for the number after "####", `boxed` or `last_number`), `correct`, `tokens`, `truncated`, `secs` and `output`.

## Reproducing the results and figures

The logs are enough to reproduce the main quantitative findings, the supporting analyses and the figures without a GPU. With Python 3.10 or newer, open a terminal in the folder that contains `scripts/` and `results/` and run:

```bash
pip install numpy scipy matplotlib
python scripts/analysis.py results
python scripts/flag_plans.py results out/flagged_main_ids.json
python scripts/make_design_figures.py out
python scripts/make_sec67_figures.py results out
python scripts/make_robustness_figure.py results out
python scripts/make_rq1_figures.py results out
```

The analysis takes a few seconds and prints to the terminal; `flag_plans.py` writes the recomputed flags, which are identical to `results/flagged_main_ids.json`, and the figure scripts write PNG files to a new `out/` folder (the commands create it). Passing `--flags FILE` to `analysis.py` uses a stored list of flagged problems instead of recomputing it.

`analysis.py` prints:

- the accuracy of each condition and D_plan, D_exec, I, G_FP, G_Q, S and B, with 95% paired-bootstrap intervals (10,000 resamples, seed 0);
- exact McNemar tests for the paired comparisons;
- the same quantities without the pilot problems, without flagged plans and without cut-off answers;
- per-pass cut-off rates, tokens, GPU time and answer-reading rules, plan statistics, the overlap of lost problems and the batch-noise check;
- the 14 problems drawn with seed 0 for the hand comparison of plans, whose labels are in `results/plan_hand_check.json`;
- two stricter scoring rules (Section IV-D5 of the paper): the strictest rule counts all answers found only by the last-number rule as wrong; the keyword check (the "middle rule" of the paper, printed as "Intermediate scoring") keeps such answers only if the output is not cut off and its last non-empty line contains "answer" or "final"; both report the same accuracy and derived metrics with 95% paired-bootstrap intervals;
- the Stage 1 gap between FP16 and 4-bit direct answers, with its interval and McNemar test, from `results/runs_colab`.

A few supporting numbers come from elsewhere: the finished-answer accuracies and equation checks of Section IV-C from `make_sec67_figures.py`, the pilot results of Appendix D from the notebooks, and the plan-error labels from the hand evaluation in `results/plan_hand_check.json`. The real-leak rates of Appendix D (2.0% of FP16 and 5.0% of 3-bit pilot plans) come from a hand check of the 50 plans in `results/pilot_plan2_flagged.json`; the verdicts of that check are not included in this repository.

A plan is flagged for leakage when, after step numbers and references such as "step 2" are removed, it contains a number that does not appear in the problem, as digits or as a number word. This is the rule of the `LEAK-V2` cell of the Kaggle notebook; `scripts/flag_plans.py` applies it to the plan logs and also prints the pilot rates of Appendix D (12.0% for FP16 and 13.0% for 3-bit plans).

## Rerunning the experiments

Rerunning the models needs one GPU with 16 GB (an NVIDIA T4 was used) and internet access to download the model and the data. A clean rerun takes about 8 GPU-hours in total. Of these, 4.83 hours are the eight main generation passes; the rest goes to building the two quantized models, the smoke test, the 4-bit reproduction and the pilot. Both clean notebooks install their own libraries, with the versions in `requirements.txt`, and download the exact model and dataset revisions used in the runs (listed under Data sources); `requirements.txt` lists the GPU environment and is not needed for the analysis above.

The two clean notebooks contain the code of the cells that produced the results, in the order needed for a run from top to bottom. The original notebooks keep their code and outputs as they were run, as the record of how the work was done; they do not run from top to bottom in a fresh session, and a note added at the top of each explains why.

### Runtime

GPU time of a clean rerun on one T4:

| Stage | Notebook and cells | Step | GPU time |
|---|---|---|---:|
| Stages 0 and 1 | `stage0_1_colab_clean`, `BUILD-4BIT` | 4-bit GPTQ build (groups of 128) | ≈ 55 min* |
| | `SMOKE` | Smoke test (5 problems, 3 runs) | 2 min |
| | `STAGE-1` | 4-bit reproduction: FP16 and 4-bit direct answers on 1,319 problems | 74 min |
| Pilot | `kaggle_main_runs_clean`, `REBUILD` | 3-bit GPTQ build (groups of 64) | 48.5 min |
| | | Pilot re-run: FP16 and 3-bit direct answers on 200 problems | 11 min |
| Main runs | `MAIN` | Eight generation passes, 10,552 outputs | 4.83 h |
| Analysis | `scripts/analysis.py` | CPU only | < 1 min |
| **Total** | | | **≈ 8.0 h** |

Generation times are the sums of the `secs` field in the logs (each batch's generation time divided among its problems); Table C1 of the paper breaks down the 4.83 hours by pass. Build times are the `Quantization took` lines in the notebook outputs. *The end of the Colab build log was not saved, so its time is estimated from the quantizer's timing table (46.7 minutes at layer 30 of 36).

These figures cover model building and generation only. Installing libraries, downloading the model (about 6 GB) and the data, loading the models (`MAIN` loads a model three times) and restarting sessions add wall-clock time that was not logged.

The project as originally run took about 10.2 GPU-hours. The extra 2.2 hours are the earlier pilot steps kept in the original Kaggle notebook as a record and not needed for a rerun: a 3-bit build with groups of 128 (52.5 min) and its pilot (12 min), a first build with groups of 64 (52.0 min) and its pilot (6 min), the planner smoke test (2 min) and the two planner-prompt pilots (9 min).

**Stages 0 and 1 (Google Colab), about 2.2 GPU-hours**

1. Open `notebooks/stage0_1_colab_clean.ipynb` in Google Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Run `START`. It installs the pinned versions and restarts Python by itself.
3. Run the remaining cells in order: `SETUP` (mounts Google Drive; outputs go to `MyDrive/coe549`), `BUILD-4BIT`, `SMOKE`, `STAGE-1` and `STAGE-1 ANALYSIS`, which prints the 4-bit gap next to the values reported in the paper. To calibrate on exactly the same 128 texts, copy `results/calibration_texts.json` to `MyDrive/coe549` first; otherwise they are drawn again from C4 with the same seed and the cell prints the start of the first text for comparison.

**3-bit model, pilot and main runs (Kaggle), about 5.8 GPU-hours**

1. Create a Kaggle notebook from `notebooks/kaggle_main_runs_clean.ipynb`. Under **Settings**, set **Accelerator** to **GPU T4 x1** and turn **Internet** on.
2. Run `START`; it installs the pinned versions and restarts Python by itself. Then run the other cells in order:
   1. `DATA`: downloads GSM8K and recreates `problems.json` and `pilot_ids.json`.
   2. `SETUP`: loads the data, the frozen prompts, the leakage filter and all helper functions.
   3. `REBUILD`: builds the 3-bit GPTQ model (groups of 64, 128 C4 windows of 2,048 tokens, seed 0) and reruns the pilot (about 60 minutes: 48.5 for the build, 11 for the pilot).
   4. `MAIN`: writes `frozen_settings.json` and runs all eight generation passes over the 1,319 problems (4.83 GPU-hours of generation, plus model loading). If the session stops, start a new one, run `START` and `SETUP`, then `MAIN` again: it continues where it stopped, keeps the original settings record and stops if the settings have changed.
   5. `FLAGS`: recomputes the leakage flags from the new plans.
   6. `ZIP`: packs the logs into `coe549_results.zip` for download.
3. Unzip `coe549_results.zip` on your own computer and analyse the new logs with the same script as above: `python scripts/analysis.py coe549`. It recomputes the main results and supporting analyses, including the leakage flags of the new plans.

Decoding is greedy, so a rerun should give the same answers, except that batch padding can change 1.0% to 3.5% of them.

### Note on `frozen_settings.json`

The settings were fixed after the pilot, and the main runs started on 11 November 2026 with the settings recorded in `results/frozen_settings.json`. The original `MAIN` cell rewrote this file each time it started, and the runs were resumed at 18:16 UTC after a session ended, with five of the eight passes complete and the sixth at 736 of 1,319 problems. The timestamp in the file is therefore the time of the resumption, not of the first start. The logs of all eight passes match the recorded settings: every pass is cut off exactly at its token limit (512 for answers, 256 for plans), and the 3-bit plans have the numbered format and flag rate of the frozen planner prompt (11.7% flagged, against 84.5% with the first prompt in the pilot). The clean notebook writes the file only before the first pass.

## Data sources

GSM8K (`openai/gsm8k`, configuration `main`) is released under the MIT license, and the calibration texts come from the C4 corpus (ODC-BY; `allenai/c4`, file `en/c4-train.00000-of-01024.json.gz`). Qwen2.5-3B-Instruct is downloaded from Hugging Face (`Qwen/Qwen2.5-3B-Instruct`) and is not included here; neither is the quantized model, which the Kaggle notebook rebuilds. The revision of the C4 file was not recorded, so the 128 calibration windows actually used are included in `results/calibration_texts.json`.

The runs used these Hugging Face revisions, as recorded in the notebook logs. The clean notebooks download exactly these revisions; the original notebooks downloaded the latest version at the time.

- GSM8K: `740312add88f781978c0658806c59bc2815b9866`
- Qwen2.5-3B-Instruct: `aa8e72537993ba99e69dfaafa59ed015b17504d1`

## Reference

[8] Z. Li et al., "Quantization meets reasoning: Exploring and mitigating degradation of low-bit LLMs in mathematical reasoning," in Proc. Int. Conf. Learn. Represent. (ICLR), 2026. https://arxiv.org/abs/2505.11574

