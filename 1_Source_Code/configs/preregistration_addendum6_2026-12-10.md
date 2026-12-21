# Preregistration Addendum 6 (2026-12-10, Pre-Freeze)

This document supplements Section 6 of Addendum 2 (2026/27 prospective test) **without modifying** any previous documents. The 2025/26 test set still has never been loaded, and `configs/frozen.json` does not exist yet. At freeze, the hashes of all seven documents will be written into `configs/frozen.json`.

## 1 Implementation

The prospective test is implemented by `scripts/forward.py`, which will be hashed along with the other scripts at freeze.

- **Data**: `forward.py download` downloads the 2026/27 SP1 and SP2 results plus upcoming matches `fixtures.csv` from football-data.co.uk, saves them to `data/raw/football_data_forward/<download_timestamp>/`, and logs the URL, size, and SHA-256. The downloaded 2026/27 results are used solely to compute pre-match form and for scoring, never for training; frozen raw data files are untouched.
- **Prediction**: `forward.py predict` generates predictions for all SP1 matches in the download whose kick-off time is still in the future, using the final ensemble models of the four preregistered variants (fitted on 2013/14–2023/24, early-stopped on 2024/25, 5 seeds) and the frozen final δ values for draws.
  - The frozen system is B+M1+M2, with B as the reference.
  - Outputs are written to `data/results/forward/`, and each file's SHA-256 and recording timestamp (UTC) are appended to `configs/forward_log.jsonl`.
  - Run once before kick-off of each matchday; kick-off times given in UK time by football-data.co.uk are converted to UTC.
- **Retrospective**: `forward.py retro` generates the same predictions for 2026/27 matches already played prior to the freeze, labelled as retro. These are not blind tests and are reported separately.
- **Scoring**: `forward.py score` scores only prediction files whose hashes still match the log file.
  - The blind test counts only predictions whose recording timestamp precedes kick-off; for any given match, only the earliest prediction is counted.
  - Reports each variant's log loss, accuracy, and macro F1, along with per-match paired differences against B and 95% bootstrap intervals.
- **Ordering prerequisite**: Predicting 2026/27 matches requires 2025/26 results for pre-match form, so prospective predictions run only after the primary analysis (`final_test.py --final`) is complete (`predict.py` rejects 2026/27 dates before that). The primary analysis runs immediately after the freeze.

## 2 Interpretation

- Section 6 of Addendum 2 remains unchanged: the Transfermarkt snapshot is not updated, so the 2026/27 fixture load mask is all 0s and B+M1 takes the gated fallback path. The prospective test therefore tests this fallback path and M2, not M1 itself.
- E★ does not participate in the prospective test (Section 5 of Addendum 4).
- Only a small number of matchdays (a few dozen matches) can be blind-tested before the deadline. Prospective results are supplementary only: effect sizes and intervals are reported, with no significance claims, and they do not replace the main test.

## 3 Single-Match Prediction (Does Not Affect Any Tests)

`predict.py --variant E*` is used to demonstrate the final recommended system: for already-played matches in 2016/17–2024/25, it retrieves predictions directly from the walk-forward reference run (where the model has not seen that season); for 2025/26 matches, it retrieves test predictions only after `final_test.py --plan-e` has run. It does not train any model and produces no new evaluation numbers. Unplayed matches have no starting line-ups, so E★ refuses to predict them.

## Unchanged Parts

Primary hypotheses H1–H3, H4, primary metric, Holm correction, data roles, system definitions, and execution order all remain unchanged.