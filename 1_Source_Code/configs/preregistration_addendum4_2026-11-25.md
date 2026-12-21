# Preregistration Addendum 4 (2026-11-25, Pre-Freeze)

This document supplements `configs/preregistration.md` (2026-10-29) and Addenda 1–3 **without modifying** those four original documents. At freeze, the hashes of all five documents will be written into `configs/frozen.json`.

**At the time of writing**:
- The 2025/26 test set has never been loaded, and no model has been fitted or evaluated on it; `configs/frozen.json` does not exist yet.
- Results **already seen**: Plan C, Plan D, new information source trials, B′ hyperparameter tuning (`data/results/tune_prime.json`), and all 9-fold walk-forward results for Plan E. Plan E was run on Google Colab, with results in `data/results/plan_e_colab_20261125-1016/`, where `plan_e.json` has SHA-256 `04b2d0f3…387b` and `scripts/plan_e.py` used had SHA-256 `5332d02c…2a80`.

**Background**: The user confirmed (the instructor allows slight deviations from the proposal for overall performance) and decided on 2026-11-25 to adopt the best-performing ensemble from Plan E as the **final recommended system**. Because this system was chosen after viewing walk-forward results, its walk-forward numbers are optimistic; the test set is its only clean evaluation. This document locks down the system and test procedure before the freeze.

## 1 Final Recommended System E★

E★ = 0.5 · N + 0.5 · DC-rolling, averaging the two models' H/D/A probabilities element-wise for each match.

- **N = B′+M2 +V+P+L**, defined by `scripts/plan_e.py` and `scripts/extra_data.py` (the hashes recorded in `frozen.json` at freeze are authoritative):
  - Inputs: 16-dim recent-form features, home and away pre-match Elo, starting line-up and squad market values (V), positional starting line-up features (P), and league indicator variables;
  - Fitting data adds the Premier League, Bundesliga, Serie A, and Ligue 1 (L);
  - Output head is the Dixon–Coles goal head; hyperparameters reuse the B′+M2 config from `configs/tuned_specs_prime.json` (dropout 0.4, hidden 32, lr 0.001), with no further tuning;
  - Standardized inputs are clipped to ±5 standard deviations; missing values are imputed with the fitting-set mean along with missingness indicators;
  - Probability average over 5 seeds (0–4); if any seed diverges, it is dropped from the ensemble and the number of dropped seeds is reported.
- **DC-rolling** = the rolling Dixon–Coles comparator model, ξ = 0.001 (already selected in `data/results/comparators_report.json`), defined by `scripts/comparators.py`.
- **Weight fixed at 0.5**, untuned. Across walk-forward, log loss for weights between 0.3 and 0.7 stays within 0.9780–0.9788; 0.5 is not a cherry-picked value.
- **Draw rule**: argmax(log P + δ·[D]). Following Section 4 of the original preregistration, final δ = **0.4** is selected from E★'s 3,420 out-of-sample predictions across all 9 folds; on confirmation set A (2024/25), sequential δ = **0.5** (selected using folds 1–8 only) is used per Section 2 of Addendum 2.

## 2 Training on the Test Set

- N: fit on La Liga 2013/14–2023/24 plus the other four leagues 2013/14–2024/25 (those leagues' 2024/25 seasons end before La Liga 2025/26 kicks off); early stop on La Liga 2024/25; predict La Liga 2025/26.
- DC-rolling: identical to the comparator in the primary analysis, updated on a rolling basis by match date using only results prior to the match in question.
- Market values use only valuations dated before the match date; starting line-ups are announced roughly 1 hour before kick-off, and this will be stated explicitly in the report.
- `plan_e.py` currently reads only up to 2024/25. Before freeze, a `--plan-e` mode will be added to `final_test.py` to perform the training above, and a dry run on 2024/25 will verify that its predictions match fold 9 of walk-forward. This code will be included in the freeze hashes. After freeze, N's inputs, hyperparameters, and ensembling method will not be modified.

## 3 Order of Execution

1. `final_test.py --final`: primary analysis (four main variants, H1–H3 with Holm correction, all comparator models), write results to disk and append hash.
2. `final_test.py --plan-c`: the four B′ variants specified in Addendum 3, written to a separate file.
3. `final_test.py --plan-e`: E★ and N, written to a **third** file.
4. Later results may not be used to alter anything from any earlier step.

## 4 Testing and Reporting

**One prespecified test (H4)**: On 2025/26, E★ achieves lower log loss than the baseline system B.
- Method identical to H1–H3 (Section 3 of the original preregistration): paired bootstrap on per-match log loss differences (E★ minus B, both using ensemble probabilities), 10,000 resamples, seed 0, yielding a one-sided p-value; α = 0.05;
- H4 forms its own family, is **not pooled** into the Holm correction for H1–H3, and does not alter the conclusions of H1–H3;
- On walk-forward: E★ − B = −0.0394 [−0.0465, −0.0324], better in 9/9 folds; accuracy 52.8% vs. 49.2%.

**Comparisons reporting only effect sizes and 95% intervals, with no significance claims** (primary metric log loss, also reporting accuracy, macro F1, per-class recall, ECE):
- E★ − DC-rolling (walk-forward: −0.0029 [−0.0067, +0.0009], 5/9 folds);
- E★ − N; N − B′+M2 (the B′+M2 from Addendum 3); E★ − B′+M2;
- Metrics that depend on δ, such as accuracy and macro F1, use final δ = 0.4 on the test set.

**Interpretation**:
- E★ was selected after viewing walk-forward results. The report must state that it is a post-hoc selection chosen from 10 Plan E variants plus one average;
- Known walk-forward findings are reported alongside: N is on par with DC-rolling (+0.0012 [−0.0058, +0.0083]); M1p provides no additional effect; without δ, E★ never predicts a draw;
- Single-season statistical power is low; focus on whether test-set direction agrees with walk-forward;
- Regardless of the outcome, results for both E★ and N will be reported in full.

## 5 Prospective Test

E★ **does not participate** in the 2026/27 prospective blind test: it requires starting line-ups released about 1 hour before kick-off, which the prospective pipeline cannot guarantee obtaining on time. The prospective test still follows Section 6 of Addendum 2.

## 6 Additions to `frozen.json`

In addition to Section 5 of Addendum 2 and Section 5 of Addendum 3, add:
- the hash of this document;
- E★'s weight (0.5), final δ (0.4), and sequential δ (0.5);
- the hash of `data/results/plan_e_colab_20261125-1016/plan_e.json`;
- hashes of the external data files used by Plan E: CSVs for the other four leagues, `player_valuations.csv.gz`, `players.csv.gz`, and the Transfermarkt match, starting line-up, and appearance tables.

## Unchanged Parts

- Primary hypotheses H1–H3, primary metric, Holm correction, data roles, and the definitions of B/M1/M2 all remain unchanged. **The baseline system remains B**; E★ is the final recommended system and is presented separately from the primary analysis in the report.
- Each analysis is run only once on the test set.
- Betting odds are not used.