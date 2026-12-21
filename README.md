# Who wins this match? La Liga home win / draw / away win prediction

Experiment repository of my COMP3057 individual capstone project (Introduction to AI and Machine Learning, 2026-27,
topic 5). LIU CHENYU.

From numbers known before kickoff, a neural network predicts the probabilities of a home win, a draw and an away win
for a La Liga match. The basic system **B** is an MLP on 16 pre-match form features. Two modules are tested in a
controlled 2x2 comparison: **M1**, a gated encoder of each team's fixture load across all competitions, and **M2**, a
Dixon-Coles goal-distribution output head. A final system **E\*** (post hoc) averages a network that also knows team
strength and line-ups with the classical Dixon-Coles model. Betting odds are never used.

This repository holds the experiments and their data: code, data, trained weights, every result file and the
figures. The report, presentation video, proposal and development notes are kept outside this repository.

## Folders

| Folder | Content |
|---|---|
| `1_Source_Code/` | The runnable project: code of B, M1 and M2, comparison switches, data and preprocessing, trained weights, every result file, the notebook and 56 unit tests. Its `README.md` explains how to run and reproduce everything |
| `2_Visualizations/` | Training curves, evaluation results, examples, module comparisons and animated charts |

Every folder has its own `README.md`. Folder numbers follow the course deliverables (1 source code, 2 visualizations);
the other deliverables are not in this repository.

## Quick start

Python 3.13 and a CPU are enough. From `1_Source_Code/`:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/predict.py "Real Madrid" "Barcelona" 2024-10-26 --variant all
.venv/Scripts/python tools/verify_reproduction.py
```

On Linux or macOS use `.venv/bin/python`. The last command checks that the recorded results are reproduced: the
freeze record, every held-out-season metric recomputed from the saved predictions, the hypothesis tests, single-match
predictions (the report-number check is skipped here, as the report is not in this repository). `scripts/final_test.py --dry-run` (30-40 minutes) refits every model and checks
that the predictions equal the cached ones.

## Third-party data

Three Transfermarkt tables (one is over GitHub's 100 MB limit), the availability records and the TabPFN weights are not
in this repository; see `HOSTING.md`. Without them everything runs except the E* single-match prediction, the TabPFN
comparator and 3 unit tests.

## Main results

Walk-forward over nine seasons (2016/17-2024/25, 3,420 matches): both modules lower B's log loss slightly (B+M1+M2
1.0130 against 1.0175). A placebo test shows that M1 mainly learns team strength, not fatigue; once Elo is in the
inputs, M1 adds nothing and M2 matters more. On the held-out season 2025/26 (380 matches, scored once after the design
was frozen), the preregistered module effects point the same way but are not significant, and E\* beats B in log loss:
-0.0264 [-0.0476, -0.0057], one-sided p = 0.006.

## Notes

The working notes and the preregistration were written in Chinese and translated into English; the preregistration
hashes refer to the originals (`1_Source_Code/configs/TRANSLATION_NOTE.md`). AI tools used: Claude Code (code, review,
figures), Gemini (translation). All design decisions are mine.
