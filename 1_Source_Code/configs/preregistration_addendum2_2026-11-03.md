# Preregistration Addendum 2 (2026-11-03, Before Stage ④)

This document supplements `configs/preregistration.md` (2026-10-29) and `configs/preregistration_addendum_2026-11-03.md` **without modifying** either original file. At freeze time, the hashes of all three files are recorded in `configs/frozen.json`.

**At the time of writing**:
- None of the Stage ④ benchmark models had been implemented or run;
- The 2025/26 test set had never been loaded.

**Motivation**: a review of the overall plan on 2026-11-03 found several details that must be locked down before seeing any benchmark results, otherwise they would become post-hoc choices.

## 1 Scope of the Main Conclusion (Clarification, Not Modification)

- The main conclusion remains as stated in Section 3 of the original preregistration: **test set 2025/26 plus confirmation data A (walk-forward fold 9, 2024/25)**, checking directional agreement between the two and examining their pooled interval.
- Stage ③'s nested walk-forward (folds 2–9) is only a supplementary unbiased walk-forward estimate, **not the main conclusion**.

## 2 Computation of δ-Dependent Metrics on Confirmation Data A

- The final δ uses all 9 folds, including fold 9. Computing δ-dependent metrics on fold 9 using the final δ would therefore be tuned in-sample.
- These metrics include macro F1, accuracy with δ, per-class recall, draw recall, and the M2-specific hypothesis "higher draw recall than B after applying δ".
- On confirmation data A, all such metrics **must use the sequential δ**, i.e., the δ selected using only folds 1–8 (the sequential output of `draw_threshold.py`).
- The final δ is used only for the test set and the 2026/27 forward test.
- Log loss and Brier score are unaffected by δ and remain unchanged.

## 3 Width of B

- The "MLP 16→64→32" specified in Section 2 of the original document is the **default width**. Width `hidden` ∈ {32, 64} is a hyperparameter in the Stage ③ unified tuning grid, treated on equal footing with lr and dropout.
- The final system uses the widths selected in `configs/tuned_specs.json`. All four main variants selected 32, matching the default.

## 4 Stage ④ Benchmark Model Specifications

Rules shared by all benchmark models:
- Same 9-fold walk-forward as the neural networks: fit on 2013/14 through v−2, early-stop or select on v−1, predict on v.
- Same 16-dimensional state features, with scaling estimated on the fit set only.
- Each benchmark selects its own δ following Section 4 of the original preregistration.
- Paired comparisons against B use the same methodology as the main table.
- Benchmarks are secondary analyses and are excluded from Holm correction.
- Configurations are selected using only the selection data (folds 1–8), with fold 9 reserved for confirmation.

| Benchmark | Inputs | Specification |
|---|---|---|
| **XGBoost** | (a) 16-dim; (b) 16-dim plus fixture calendar (same fixture fields as M1, excluding absences) | 8 configurations = max_depth {3, 6} × learning_rate {0.03, 0.1} × min_child_weight {1, 10}; fixed subsample 0.8, colsample_bytree 0.8, reg_lambda 1, objective multi:softprob; up to 2,000 trees with early stopping on season v−1 by log loss (patience 50 rounds); averaged over 5 seeds (0–4) |
| **TabPFN v2** | 16-dim | `tabpfn==9.2.0`, loaded offline from local weights `data/external/tabpfn_weights/v2/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` (SHA-256 `cf8c519c…0e49`); all other settings default, no tuning, no temperature scaling; fit set is 2013/14 through v−1 (TabPFN has no early stopping, so season v−1 is folded into the fit set); averaged over 5 seeds (random_state 0–4) |
| **Classical Dixon–Coles** | Scorelines only | Jointly fitted on La Liga and Segunda (shared team parameters), time decay ξ ∈ {0, 0.001, 0.002, 0.003, 0.005}/day selected by log loss on folds 1–8. **Primary benchmark is the "frozen at season start" version**, matching the neural networks' frozen test-season weights; the "rolling refit every matchday" version is exploratory |
| **Classical Elo** | Pre-match Elo difference | Per the previous addendum (K = 20, home advantage 60, goal-difference weighting, 2/3 carryover, single shared rating pool across La Liga and Segunda, same-day matches updated together after full time), code in `scripts/elo.py`; Elo difference → multinomial logistic regression fitted on the fit set only |
| **Elo Encoder** | B + Elo fed through the M1 encoder | Same hyperparameters as tuned B+M1; schedule and load removed; runnable only via `elo.run`, which rejects any configuration that zeroes out Elo (drop containing absence) |

- Package versions (xgboost, tabpfn, torch, scikit-learn) are pinned in `requirements.txt` at install time and recorded in `frozen.json` at freeze time.
- If TabPFN exceeds the officially recommended sample limit on any fold's fit set or fails to run, record the reason and substitute HistGradientBoosting per the roadmap.

## 5 Freeze Checklist (`configs/frozen.json`)

`frozen.json` must contain the following items, and `final_test.py --final` verifies every hash on startup and refuses to run on any mismatch:
1. SHA-256 hashes of all `scripts/*.py` files and `requirements.txt`;
2. Hashes of the original preregistration and both addendum files;
3. Hashes and contents of `configs/tuned_specs.json`, `configs/variants.json`, and `configs/grid.json`;
4. Final δ for every model (including benchmark models);
5. Elo configuration and hashes of `context_v2.csv`, `context_v2_elo.csv`, and the `features` files;
6. Hashes of all 30 raw CSV files in `data/raw/football_data_manual/` and the hash of the TabPFN weights;
7. Seed list (0–4).

To prevent accidental modification, `run_variants.py` has been updated so that if an existing `tuned_specs.json` differs from a re-run result, it stops **without overwriting**; replacement requires explicitly passing `--overwrite`.

## 6 2026/27 Forward Test

**Genuine prospective predictions**
- After freeze, before kickoff of each matchday, generate predictions for all matches in that round using the frozen system and save them to `data/results/forward/<round>_<generation_date>.csv`.
- Simultaneously append the file's SHA-256 hash and generation timestamp to `configs/forward_log.jsonl`.
- Around 12-01, score them against manually downloaded results. Only predictions logged before kickoff count as "blind test"; matches already played prior to freeze are labeled separately as "retrospective".

**Meaning of M1 in the forward test**
- The Transfermarkt snapshot ends at 2026-07 and is **not updated** so that no data change after freeze. Consequently, the 2026/27 fixture mask is all zeros, and B+M1 actually follows the gate fallback path.
- For H1, the forward test only verifies whether the gate falls back to B when fixture data are absent, not M1 itself. The report will interpret it accordingly.

## Unchanged Parts

- Primary hypotheses H1–H3, primary metric, Holm correction, data roles, system definitions, and "run the test set once only" all remain unchanged.
