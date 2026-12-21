# Preregistration Addendum (2026-11-03)

This document supplements `configs/preregistration.md` (2026-10-29) **without modifying** the original text. The SHA-256 of the original document remains as recorded in `configs/preregistration.sha256`. At freeze, the hashes of both documents will be written into `configs/frozen.json`.

## Background

After Stage ③, an M1 mechanism verification was conducted (`01_Project_Notes/M1_Mechanism_Verification_Placebo_and_Strength_Control_2026-11-03.md`), with the following findings:
- A placebo (swapping in fixture calendar information from the "next match") achieved gains comparable to M1;
- Providing only the competition type of the previous match was the most stable signal;
- Pre-match Elo alone already achieved a −0.021 log loss improvement, and adding fixture load on top of Elo gave 0 incremental gain.

**Conclusion**: M1's gain acts mainly as a proxy for team strength rather than fatigue.

On 2026-11-03, the user selected Plan **A + B**.

## Decisions

**A. Primary Hypotheses and System Definitions Unchanged**
- Primary hypotheses H1–H3, primary metric, Holm correction, data roles, and the definitions of B/M1/M2 are all executed as written in the original preregistration.
- The report will state candidly that M1's gain is primarily a proxy for team strength rather than a fatigue effect, with the mechanism verification included as evidence.
- H1 is reinterpreted as "the gain brought by pre-match fixture calendar information acting (primarily) as a proxy for team strength", dropping any claim of a fatigue effect.

**B. Add a Representative Comparator: Elo**
- Two models are added to the Stage ④ comparators:
  - **Classic Elo**: pre-match Elo difference → H/D/A probabilities, mapped via multinomial logistic regression fitted strictly on each fold's fitting set;
  - **Elo Encoder**: the `elo_only` variant from `validate_m1.py`, i.e., B plus Elo fed through the M1 encoder.
- Elo settings follow `validate_m1.py` with no further tuning before freeze: K = 20, home advantage 60, goal-difference weighting, 2/3 carry-over at season start, a shared rating pool across La Liga and Segunda, and same-day matches updated together only after play.
- Comparators belong to secondary and exploratory analysis and are excluded from Holm correction.

**C. Post-Hoc Exploratory Analysis (Not Primary Analysis)**
- Add Elo to the base inputs (B′ = 16-dim + both teams' Elo) and re-run M1 and M2 on top of B′.
- Labelled in the report as "post-hoc, exploratory", reporting only effect sizes and intervals.
- Conducted on walk-forward only; on the test set, C may only be run after the primary analysis is completely finished, and must be labelled separately.

## Unchanged Parts

- The test set is still run only once after the freeze.
- The split between selection data and confirmation data, the final δ selection procedure, and the 5-seed ensemble all remain unchanged.