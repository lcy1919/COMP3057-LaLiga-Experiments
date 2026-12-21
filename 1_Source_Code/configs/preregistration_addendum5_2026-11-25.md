# Preregistration Addendum 5 (2026-11-25, Pre-Freeze)

This document supplements Addendum 4 **without modifying** it. At freeze, the hashes of all six documents will be written into `configs/frozen.json`. The 2025/26 test set still has never been loaded, and `configs/frozen.json` does not exist yet.

## Background

During the implementation and code review of `final_test.py --plan-e`, two issues were found:

1. **Match linking method**: Matches in La Liga and the other leagues were previously linked to Transfermarkt match records by "competition, date, scoreline", which made feature computation depend on the outcome of the match itself. This has now been changed to linking by "competition, date, home team, away team", without using the scoreline (`Values.game` in `scripts/extra_data.py`).
   - Linking for all 4,940 La Liga matches is completely unchanged (4,938 matches linked successfully; the 2 previously unlinked matches remain unlinked).
   - In the other leagues, 3 fitting-set matches changed from unlinked to linked, so only the market value and positional features of those 3 rows changed.
   - The team-name-to-club mapping table is still obtained by scoreline voting. This is purely a name-to-club identity mapping and does not enter any match's features. This will be explicitly stated in the report.
2. **Reference results**: Neural network training trajectories differ across machines and torch versions. B′+M2's inputs are unaffected by point 1, yet local reruns differed from Colab predictions by up to 0.033, with 1 out of 45 seed×fold runs stopping at a different early-stopping epoch. Thus Colab results cannot be reproduced bit-for-bit locally, making dry-run verification impossible.

## Changes

- N in Addendum 4 is unchanged: inputs, hyperparameters, clipping, 5 seeds, and the definition E★ = 0.5·N + 0.5·DC-rolling all remain unchanged. Only feature computation switches to the linking method in point 1 above.
- **Reference results are switched to a local rerun** using the exact code to be frozen: `data/results/plan_e_reference_20261125/` (`plan_e.py --system`, running only B′+M2 and N).
  - `plan_e.json` SHA-256 `ba2870c6…4dc5`; N predictions `Bp_M2_V_P_L_9042f2d4_bc25336c.npz` SHA-256 `40eb449e…def2`.
  - At freeze, the files in this directory will be recorded in place of `plan_e.json` from the Colab directory listed in Section 6 of Addendum 4. The Colab results are retained as an exploratory record.
- Training for N is fixed to single-threaded execution (matching `plan_e.py`'s walk-forward runs), because different thread counts alter floating-point rounding.
- `final_test.py --dry-run` requires N's predictions on 2024/25 to match fold 9 of the local reference bit-for-bit (tolerance 1e-6). This passed on 2026-11-25: difference is 0 and early-stopping epochs match. The dry run also checks one more property: when extending the feature table from 2023/24 to 2024/25, all earlier rows remain completely identical. This rehearses the "extend to 2025/26" step at test time.

## Numbers Recomputed with the New Reference (Walk-Forward 9 Folds, 3,420 Matches)

| | Colab (Addendum 4) | Local Rerun |
|---|---|---|
| N log loss | 0.9822 | 0.9830 |
| E★ log loss / accuracy | 0.9780 / 52.8% | 0.9781 / 52.8% |
| E★ − B | −0.0394 [−0.0465, −0.0324], 9/9 | −0.0394 [−0.0462, −0.0325], 9/9 |
| E★ − DC-rolling | −0.0029 [−0.0067, +0.0009], 5/9 | −0.0028 [−0.0065, +0.0009], 5/9 |
| N − DC-rolling | +0.0012 | +0.0021 [−0.0056, +0.0097], 4/9 |
| Final δ / 2024/25 sequential δ | 0.4 / 0.5 | 0.4 / 0.5 |

The conclusions are identical to Addendum 4. The weight of 0.5 is unchanged (log loss across 0.3–0.7 lies in 0.9781–0.9791).

## Unchanged Parts

Everything else in Addendum 4 remains unchanged: the test method and status of H4, the execution order (primary analysis → B′ → E★), reporting conventions, exclusion from the prospective test, and non-use of betting odds.