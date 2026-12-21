# Preregistration Addendum 3 (2026-11-15, Pre-Freeze)

This document supplements `configs/preregistration.md` (2026-10-29) and the two 2026-11-03 addenda **without modifying** those three original documents. At freeze, the hashes of all four documents will be written into `configs/frozen.json`.

**At the time of writing**:
- The 2025/26 test set has never been loaded; neither `final_test.py` nor `frozen.json` has been written yet.
- Results **already seen**: all 9-fold walk-forward results for Plan C (`data/results/plan_c.json`, SHA-256 `1e41e755…3c67`), as well as the Stage ④ comparator results and Stage ⑤ analysis.

**Background**: Section C of Addendum 1 specifies that on the test set, Plan C "may only be run after the primary analysis is completely finished, and must be labelled separately." On 2026-11-15, the user decided to take the four B′ variants into the test set. This document locks down the procedure before the freeze so that it does not become a choice made after seeing test results.

## 1 B′ Variants Entering the Test Set

Only the following four variants, defined by `scripts/plan_c.py` (SHA-256 `a9486a32…3e2`; the hash recorded in `frozen.json` at freeze is authoritative):

| Variant | Input | Hyperparameters (reused from the corresponding main variant in `configs/tuned_specs.json`, no retuning) | Final δ |
|---|---|---|---|
| B′ | 16-dim + home and away pre-match Elo | B config | 0.4 |
| B′+M1 | Same as above, plus fixture load (missing zeroed) | B+M1 config | 0.4 |
| B′+M2 | Same as B′, Dixon–Coles output head | B+M2 config | 0.4 |
| B′+M1+M2 | Same as B′+M1, Dixon–Coles output head | B+M1+M2 config | 0.4 |

- Elo settings follow Section B of Addendum 1 (`scripts/elo.py`), with no further adjustments.
- Final δ values were selected following Section 4 of the original preregistration using each variant's 3,420 out-of-sample ensemble predictions across all 9 folds; the values are already in `plan_c.json` and will be written into `frozen.json`.
- Final training is identical to the main variants (Section 2 of the original preregistration): fit on 2013/14–2023/24, early stopping on 2024/25, probability averaging across 5 seeds (0–4).
- After freeze, no further hyperparameter tuning for B′, no input changes, and no new B′ variants will be added.
- **The average ensemble of B′ and Dixon–Coles will not enter the test set**; only its walk-forward results are kept.

## 2 Order of Execution

1. `final_test.py --final` completes the primary analysis first: the four main variants, H1–H3 with Holm correction, and all comparator models. The result file is written to disk and its SHA-256 is appended to `configs/preregistration.sha256`.
2. Only afterwards are the four B′ variants fitted and evaluated on the test set, with results written to a **separate** file.
3. Test results for B′ may not be used to modify anything from Step 1.

## 3 Reporting

- Labelled as "post-hoc, exploratory" and placed in a table separate from the main table; **excluded from Holm correction and with no significance claims**, reporting only effect sizes and 95% intervals.
- The paired comparisons to report are fixed in advance (all using ensemble probabilities; primary metric log loss, also reporting accuracy, macro F1, and per-class recall):
  - B′ − B;
  - B′+M1 − B′, B′+M2 − B′, B′+M1+M2 − B′, and the 2×2 decomposition on B′ (M1 main effect, M2 main effect, interaction);
  - B′+M2 − Dixon–Coles (frozen version).
- Metrics depending on δ on confirmation set A (2024/25) use sequential δ per Section 2 of Addendum 2; final δ is used only on the test set.
- Interpretation rules follow Section 3 of the original preregistration: single-season statistical power is low, so focus on whether test-set direction agrees with walk-forward. Known walk-forward findings are reported alongside: on B′, the M1 main effect is 0; the M2 main effect is −0.0049 [−0.0078, −0.0020], but it showed no improvement on the single 2024/25 season.
- Regardless of the test outcome, results for all four B′ variants will be reported.

## 4 Prospective Test

B′ variants **do not participate** in the 2026/27 prospective blind test. The prospective test still follows Section 6 of Addendum 2, using only the preregistered system.

## 5 Additions to `frozen.json`

In addition to the 7 items in Section 5 of Addendum 2, add:
- the hash of this document;
- the final δ values for the four B′ variants;
- the hash of `data/results/plan_c.json` (`scripts/plan_c.py` is already covered under "all `scripts/*.py`").

## Unchanged Parts

- Primary hypotheses H1–H3, primary metric, Holm correction, data roles, and the definitions of B/M1/M2 and the final system all remain unchanged. The baseline system remains B.
- The primary analysis is run only once on the test set.