# Preregistered Analysis Plan (Preregistration)

- Written: 2026-10-29, roadmap Stage ②½.
- At the time of writing, none of the following had occurred:
  - B+M1+M2 had no results yet;
  - Unified hyperparameter tuning (Stage ③) had not started;
  - Benchmark models (Stage ④) had not been implemented;
  - The 2025/26 test set had never been loaded.
- Results already inspected beforehand:
  - Walk-forward (9 folds) for B, B+M1, and its ablations;
  - Walk-forward (9 folds) for B+M2;
  - Single-season results for 2024/25.
- Upon freeze, the SHA-256 hash of this file is written into `configs/frozen.json`. Any post-freeze changes require a separate amendment document while keeping this original intact.

## 1 Data Roles

| Role | Data | Purpose |
|---|---|---|
| Selection data | Walk-forward folds 1–8 (evaluation seasons 2016/17–2023/24) | Select hyperparameter configurations (Stage ③) |
| Confirmation data A | Walk-forward fold 9 (evaluation season 2024/25) | Report post-tuning performance; excluded from configuration selection |
| Confirmation data B | Test set 2025/26 (380 matches) | Run once only after freeze |
| Forward | 2026/27 matches up to the download date | Supplementary experiment; does not replace the primary test |

The draw threshold δ is a decision rule rather than a hyperparameter. It is chosen using out-of-sample predictions across all 9 folds following the procedure in Section 4. Because δ does not alter log loss or Brier score, it does not affect testing of the primary hypotheses.

## 2 System Definitions (Fixed Regardless of Results)

- **B**: MLP 16→64→32 with a softmax output head.
- **M1**: Fixture-load gated encoder, **fixture calendar only**; absence inputs are zeroed out.
  - The definition of B+M1 remains fixed regardless of whether M1's gain persists after tuning.
- **M2**: Dixon–Coles goal-distribution output head, **retaining τ_ρ**.
  - Although the learned ρ ≈ 0 in Stage ①, τ is part of the proposal definition and is retained in the main configuration.
  - A version without τ is kept as an ablation.
- **Final system**: probability average (ensemble) over 5 seeds (0–4). All main tables, paired differences, and test results use the ensemble; standard deviations across individual seeds are reported separately.
- **Final training**:
  - Hyperparameters: configuration chosen on the selection data in Stage ③;
  - Fit on 2013/14–2023/24, early stop on 2024/25;
  - δ uses the "final δ" from Section 4.
  - Note: this supersedes the older wording in Planning Stage 6 item 2 ("set δ on 2024/25").

## 3 Metrics and Hypotheses

**Primary metric**: log loss of H/D/A probabilities (a strictly proper scoring rule).

**Primary hypotheses** (one-sided: variant achieves lower log loss than B), 3 in total, Holm-corrected at overall α = 0.05:
- H1: B+M1 outperforms B
- H2: B+M2 outperforms B
- H3: B+M1+M2 outperforms B

**Testing method**: on the 2025/26 test set, run a paired bootstrap on match-level log-loss differences (variant minus B, both using ensemble probabilities) with 10,000 resamples and seed 0 to obtain one-sided p-values, then apply Holm correction.
- Report 95% confidence intervals alongside p-values.
- Also report the same directional test on confirmation data A (the 2024/25 fold).

**Interpretation rules**:
- Statistical power on a single test season is low: roughly 15% for a 0.004 effect. Therefore, focus on effect sizes and confidence intervals rather than treating significance as pass/fail.
- The primary conclusion rests on whether the test set and confirmation data A agree in direction, together with their pooled interval.
- On walk-forward validation, call a result "significant" only when block bootstrap, per-fold t-interval, and the count of improved folds all support it.

**M2-specific hypotheses** (secondary, excluded from Holm correction):
- Reliability error (binned ECE) of P(D) is lower than B;
- After applying δ, draw recall is higher than B (each using its own δ).

**Secondary metrics**: accuracy, macro F1, Brier, per-class recall, confusion matrix. Report both argmax and δ results. Required course metrics are still reported, labeled as secondary.

**Exploratory** (report effect sizes and intervals only; draw no significance conclusions):
- Subsets: congestion S1 (either team with ≤3 rest days), S2 (rest-day difference ≥2 days), absence ≥1, draw matches, close-match (last-5-match points difference ≤2);
- Ablations: B+concat, B+M1+absence, B+M1+absence_dev, absence only, B+M2 without τ, B+M2 plus cross-entropy;
- Early vs late season;
- 2026/27 forward test.

## 4 Draw Decision Rule δ

- **Rule**: predicted class = argmax(log P + δ·[class = D]).
- **Grid**: −0.5 to +1.0 in steps of 0.1.
- **Objective**: macro F1; break ties in favor of the smaller δ.
- **Each model tunes its own δ** under the same procedure rather than sharing a single value. The two simple baselines (majority class, frequency predictor) do not use δ.
- **Out-of-sample evaluation**: δ for fold v is chosen using only out-of-sample ensemble predictions from folds 1 to v−1; fold 1 uses δ = 0.
- **Final δ**: chosen using all 3,420 out-of-sample ensemble predictions across all 9 folds.
  - After Stage ③ tuning, re-select δ using the out-of-sample predictions of the chosen configuration;
  - Record the selected δ in `frozen.json`.

## 5 Disallowed Actions After Freeze

- Do not add new features, change the main configurations, change δ, or change seeds.
- Do not modify anything in response to test results. If a bug is discovered afterward, fix it, report both versions of the results, and explain the cause.
