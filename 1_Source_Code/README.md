# Who wins this match? La Liga home win / draw / away win

COMP3057 individual capstone project (topic 5 of the Project Topic Guide). From numbers known before kickoff, a
neural network predicts the probabilities of a home win, a draw and an away win for a La Liga match.

- **Basic system B**: an MLP on 16 pre-match form features, softmax over H/D/A.
- **Module M1, fixture-load encoder**: rest days, matches in the last 7 and 14 days and the previous competition
  of both teams, encoded and fused into the hidden layer through a learned gate with a coverage mask.
- **Module M2, Dixon-Coles goal head**: the network outputs expected goals for both sides; a score matrix with the
  Dixon-Coles low-score correction gives H/D/A, and the model is trained on the likelihood of the actual score.
- **Controlled comparison**: B, B+M1, B+M2, B+M1+M2 with the same folds, seeds and tuning budget.
- **Final recommended system E\*** (post hoc, addenda 4-5): E\* = 0.5 N + 0.5 Dixon-Coles (updated during the
  season), where N is B with both teams' Elo, the M2 head, line-up market values by position (Transfermarkt, dated
  before the match) and four more leagues as extra training rows. The preregistered comparison still uses B.

Betting odds are never used as inputs. The current match's score and statistics are never used as inputs.

This folder is the runnable project: code, data, trained weights, the notebook and every result file. All commands
below are run from this folder. Figures of the results are in `../2_Visualizations/`; see `../README.md`.

## Quick start

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install -r requirements.txt
```

```bash
.venv/Scripts/python scripts/predict.py "Real Madrid" "Barcelona" 2024-10-26 --variant all
```

On Linux or macOS use `.venv/bin/python`. Python 3.13, CPU only; PyTorch 2.14. All commands are run from the
project root. The last command prints both teams' pre-match records, the three probabilities and the predicted result
for the basic system and each module variant (the first call trains the small ensembles, about a minute, then caches
them).

The notebook `COMP3057_demo.ipynb` walks through the system and the main results with figures. It is stored with
its outputs. To re-run it without installing Jupyter:

```bash
.venv/Scripts/python tools/run_notebook.py COMP3057_demo.ipynb
```

With Jupyter installed (`pip install notebook`), open it with the project environment as the kernel and choose
*Run All*.

## Results so far

Walk-forward evaluation: for each season v from 2016/17 to 2024/25 the models are fit on 2013/14 .. v-2, early-stopped
on v-1 and evaluated on v (9 seasons, 3,420 out-of-sample matches). Every number is a 5-seed ensemble.

| Model | Log loss | Accuracy | Macro F1 with the draw rule |
|---|---|---|---|
| Majority result / training frequencies | - / 1.069 | 0.451 | 0.207 |
| **B** (basic) | 1.0175 | 0.492 | 0.412 |
| **B+M1** | 1.0139 | 0.500 | 0.415 |
| **B+M2** | 1.0162 | 0.499 | 0.411 |
| **B+M1+M2** (complete system) | 1.0130 | 0.501 | 0.415 |
| XGBoost, 16 features | 1.0259 | - | - |
| TabPFN v2 | 1.0195 | 0.499 | - |
| Elo + logistic regression | 0.9929 | 0.518 | 0.436 |
| Dixon-Coles (classical, frozen at season start) | 0.9862 | 0.517 | 0.449 |
| B' = B + Elo inputs (exploratory) | 0.9961 | 0.518 | 0.447 |
| B'+M2 (exploratory) | 0.9910 | 0.517 | 0.446 |
| Dixon-Coles, updated during the season | 0.9809 | 0.525 | 0.453 |
| N = B'+M2 (tuned) + values, positions, 4 leagues | 0.9830 | 0.528 | 0.455 |
| **E\* = 0.5 N + 0.5 Dixon-Coles** (final recommended) | **0.9781** | **0.528** | **0.458** |

Macro F1 uses the draw rule on seasons 2-9 (the rule's threshold is chosen on earlier seasons only). The last three
rows come from the reference run in `data/results/plan_e_reference_20261125/`.

What the comparison shows, stated as it is:

- Both modules move log loss in the right direction on B, by a small amount: B+M1 -0.0036 (t interval over seasons
  [-0.0070, -0.0003]), B+M2 -0.0013 (interval crosses 0), both -0.0045 (crosses 0).
- A placebo test shows that M1's gain on B is mostly a proxy for team strength, not fatigue. Once Elo is in the
  inputs (B'), M1 adds nothing (main effect 0.0000) and M2 adds more than before (-0.0049, [-0.0078, -0.0020]).
- Classical team-strength models beat every network that sees only recent form. B' closes most of that gap. B' was
  defined after seeing the comparators, so it is reported as post hoc and exploratory; the preregistered system
  keeps B.
- With team strength in place, results alone are exhausted (a network correcting a Dixon-Coles prior gains
  +0.0005). What helps is who plays: line-up values, position groups and more leagues bring the network level with
  Dixon-Coles, and their average E\* beats B by 0.0394 in log loss ([-0.0462, -0.0325]) and 3.7 points in accuracy,
  in all nine seasons. E\* was chosen after seeing these results, so the test season is its first clean evaluation.
- No model predicts draws by highest probability. The draw rule raises draw recall from 0 to about 0.3-0.4 and macro
  F1 from about 0.36 to 0.41-0.45, at a cost of 3-5 points of accuracy.

**Test season 2025/26: not scored yet.** It is scored once, after the design is frozen (see *Final test*). Its
results will be written to `data/results/final/`.

## Layout

| Path | Content |
|---|---|
| `scripts/` | all code (see *Scripts*) |
| `configs/` | comparison variants, tuning grid, selected hyperparameters, preregistration and its addenda |
| `tests/` | unit tests |
| `data/raw/` | football-data.co.uk season files (SP1 La Liga, SP2 Segunda, 2012/13-2026/27; E0, D1, I1, F1, 2012/13-2024/25) |
| `data/external/` | Transfermarkt calendar, line-ups, appearances and player valuations; availability data; TabPFN weights |
| `data/processed/` | `features_v1.csv` (16 form features), `context_v2.csv` (M1 context), `context_v2_elo.csv` |
| `data/results/` | result JSON files, figures, and prediction caches |
| `colab/` | the Colab notebook and override used for the Plan E run on Google Colab |
| `COMP3057_demo.ipynb` | demonstration notebook |
| `tools/` | report figures, report PDF, video animations, notebook runner, Colab bundle, reproduction check |

## Data

| Source | Use | Downloaded |
|---|---|---|
| football-data.co.uk, `mmz4281/<season>/SP1.csv` and `SP2.csv` | results: Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR. Segunda results only extend team histories for promoted teams; they are never labels | 2026-10-22 and 2026-10-26 by script; downloaded again by hand on 2026-11-03 (`data/raw/football_data_manual/`) and found identical cell for cell |
| Transfermarkt datasets (`dcaribou/transfermarkt-datasets`) | calendar of all competitions, for rest days and match counts (M1) | 2026-10-22, 2026-10-26; snapshot current to July 2026 |
| `withqwerty/availability-data` | injuries and suspensions; ablation only, not in the main M1 configuration; licence unclear, used for course analysis only | 2026-10-26 |
| TabPFN v2 classifier weights (Prior Labs, Hugging Face) | comparator | 2026-11-03 |
| football-data.co.uk, `E0`, `D1`, `I1`, `F1` (England, Germany, Italy, France), 2012/13-2024/25 | extra training rows for N only; never evaluated (`data/raw/football_data_2026-11-25_other_leagues/`) | 2026-11-25 |
| Transfermarkt datasets: `player_valuations`, `players` | market values dated strictly before each match, joined to the announced starting line-ups (N only) | 2026-11-25 |

Seasons: 2012/13 warm-up (history only), 2013/14-2023/24 training, 2024/25 validation, 2025/26 test, 2026/27
forward. Each `audit.json` next to the raw files records URL, size and SHA-256.

## Reproducing the results

The repository ships the processed tables, result files and prediction caches, so every report script below runs
from cache in seconds to minutes. A cache is keyed on a fingerprint of the code, inputs and library versions that
determine it; deleting a cache folder (or changing that code) makes the script retrain.

Steps 1-2 need the network and are only required to rebuild from scratch.

| # | Command (`.venv/Scripts/python scripts/...`) | Produces | Time from scratch (CPU) |
|---|---|---|---|
| 1 | `audit_football_data.py`, `download_football_data_extra.py` | `data/raw/` | minutes |
| 2 | `audit_external_sources.py`, `download_availability_round3.py` | `data/external/` | minutes |
| 3 | `build_features.py` | `data/processed/features_v1.csv` | seconds |
| 4 | `availability_feasibility.py`, then `annotate_context.py` | `context_v2.csv` and its audit | minutes |
| 5 | `verify_all.py` | data, leakage and metric checks | minutes |
| 6 | `walk_forward.py`, `walk_forward_m1.py`, `walk_forward_m2.py` | first walk-forward results of B, M1, M2 and ablations | about 10-20 min each |
| 7 | `run_variants.py` | equal-budget tuning (4 variants x 8 configurations), `configs/tuned_specs.json`, 2x2 ablation | about 1 h |
| 8 | `draw_threshold.py --tuned` | draw-rule thresholds and figure | seconds after step 7 |
| 9 | `validate_m1.py` | placebo and Elo checks of what M1 learns | about 20 min |
| 10 | `comparators.py all`, then `comparators_report.py` | XGBoost, TabPFN, Dixon-Coles, Elo; `comparators_report.json` | TabPFN several hours; the rest about 20 min |
| 11 | `analysis.py` | required metrics, confusion matrices, early/late season, error examples, reliability, training curves | minutes |
| 12 | `plan_c.py` | exploratory B' = B + Elo, 2x2 | about 10 min |
| 13 | `tune_prime.py`, `plan_d.py` | tuned B' variants (`configs/tuned_specs_prime.json`); network on a Dixon-Coles prior | not measured |
| 14 | `plan_e.py` (all 10 variants) or `plan_e.py --system` (N and its base only) | plan E; `--system` makes the reference run of E\* | about 1 h on Colab for all; about 30 min locally for `--system` |
| 15 | `final_test.py --dry-run --tabpfn` | rehearsal of the final test on 2024/25; must reproduce the walk-forward caches and the E\* reference | about 30-40 min |

Times are rough estimates for one 8-thread laptop CPU; they were not measured step by step. Results are deterministic
for fixed seeds on the pinned library versions **on the same machine and thread count** (a run on Colab differs in
rounding; see addendum 5); `final_test.py --dry-run` is the check that a fresh fit reproduces the cached predictions.
`tools/make_colab_bundle.py` packs what `plan_e.py` needs into a zip and a notebook for Google Colab.

Unit tests (56):

```bash
.venv/Scripts/python -m unittest discover -s tests
```

All 56 tests pass (1 is skipped by design once the test season has been scored). In the GitHub copy, 3 of them need the third-party data kept on Google Drive (see `../HOSTING.md`).

### Switching between comparison variants

- `configs/variants.json` defines the four variants as model specs, e.g. `"B+M1+M2": {"kind": "gated", "head": "dc",
  "drop": "absence"}`. `kind` is `b` (basic), `gated` (M1) or `concat` (ablation of the gate); `head` is `softmax`,
  `dc` (M2) or `poisson` (M2 without the correction); `drop` zeroes input groups (`absence`, `schedule`, `load`,
  `comp`).
- `configs/grid.json` is the tuning grid shared by all variants; `configs/tuned_specs.json` holds the selected
  hyperparameters and is what every later script uses.
- Any spec can be run directly: `oos.run({"kind": "gated", "head": "dc", "drop": "absence"})` returns the walk-forward
  predictions of every seed (and caches them).
- `scripts/predict.py ... --variant B|B+M1|B+M2|B+M1+M2|all` runs a single match through a variant.

## Predicting a match

```bash
.venv/Scripts/python scripts/predict.py "Girona" "Betis" 2025-01-08 --variant B+M1+M2
```

Any pair of teams and any date from 2016/17 on. Team names are those of football-data.co.uk (`Ath Madrid`,
`Ath Bilbao`, `Sociedad`, `Espanol`, `Vallecano`, ...); a wrong name prints the closest matches. `--json` prints the
full result, including the 16 feature values, each team's last five matches and, for M2 variants, the score matrix.
In Python: `predict.predict_match(home, away, 'YYYY-MM-DD', variant)`.

The model used is the one trained for that date's season under the walk-forward protocol, so it has never seen the
season it predicts. If the fixture is in the annotated calendar, M1 receives its real context; otherwise the coverage
mask is 0 and M1 falls back to the basic path. Dates from 2025/26 on are refused until the test season has been scored.
`--variant E*` shows the final recommended system for a **played** fixture of 2016/17-2024/25 (2025/26 after
`final_test.py --plan-e`): its probabilities, its two components (N and Dixon-Coles) and both starting XIs' market
values. They come from predictions made without that season's data; an unplayed fixture has no line-up, so E\* refuses
it:

```bash
.venv/Scripts/python scripts/predict.py "Real Madrid" "Barcelona" 2024-10-26 --variant "E*"
```

## Final test

The analysis plan was written before the results it governs: `configs/preregistration.md` and six addenda, with
their SHA-256 in `configs/preregistration.sha256`. Primary metric: log loss. Hypotheses H1-H3: B+M1, B+M2 and
B+M1+M2 each improve on B; Holm correction. Addenda 4-5 fix E\* and its single test H4 (E\* improves on B; its own
family, not in the Holm correction) before the freeze.

| Command | Effect |
|---|---|
| `final_test.py --dry-run [--tabpfn]` | rehearsal on 2024/25; no 2025/26 result reaches a model or a metric |
| `final_test.py --freeze` | writes `configs/frozen.json`: hashes of all scripts, configurations, preregistration, data and weights, the final draw thresholds and the seeds |
| `final_test.py --final` | verifies every hash, then scores 2025/26 once: four variants, H1-H3, all comparators. Refuses to run twice |
| `final_test.py --plan-c` | afterwards only: the four exploratory B' variants, written to a separate file |
| `final_test.py --plan-e` | after `--plan-c` only: N and E\*, H4 and the fixed comparisons, written to a third file |
| `final_test.py --dry-run --only-plan-e` | the E\* part of the rehearsal alone |

### Forward test on 2026/27 (addenda 2 and 6)

After `--final`, the frozen system predicts each remaining 2026/27 round before kickoff. Before every round:

```bash
.venv/Scripts/python scripts/forward.py download
```

```bash
.venv/Scripts/python scripts/forward.py predict
```

`download` stores the current results and fixtures from football-data.co.uk with an audit file; `predict` writes the
four variants' predictions for every fixture still ahead and appends the file's SHA-256 to `configs/forward_log.jsonl`.
`forward.py retro` predicts the 2026/27 matches played before the freeze (marked retro, not blind), and
`forward.py score` scores only logged predictions, counting as blind those logged before kickoff.
M1 has no calendar for 2026/27, so the forward test checks its fall-back path, not M1 itself.

After `--freeze`, any change to a file under `scripts/` or to a hashed data or configuration file makes `--final`
refuse to run.

## Scripts

| Script | Role |
|---|---|
| `pilot_check.py` | seasons and splits (single source), loading of result files, pilot statistics |
| `build_features.py` | the 16 form features; `Form` holds the rolling pre-match records |
| `annotate_context.py` | pre-match context of every match for M1, with coverage masks |
| `models.py` | B, M1 gate and M2 head in one `Model`; training loop with early stopping; prediction |
| `train_simple.py`, `train_m1.py` | feature and context matrices (scaling from the fit split only), metrics |
| `oos.py` | walk-forward folds, per-variant fitting, fingerprinted prediction cache |
| `fitting.py` | the same fit on an explicit fit / early-stop / evaluation split (final test, plan C, `predict.py`) |
| `run_variants.py` | tuning, selection on folds 1-8, nested estimate, 2x2 ablation |
| `draw_threshold.py` | the draw rule and its threshold |
| `validate_m1.py`, `elo.py` | mechanism checks for M1; pre-match Elo |
| `comparators.py`, `comparators_report.py` | representative methods and their report |
| `analysis.py` | required evaluation and figures |
| `plan_c.py`, `tune_prime.py` | exploratory B'; its equal-budget tuning |
| `plan_d.py` | network whose M2 head corrects a Dixon-Coles prior |
| `extra_data.py`, `plan_e.py` | other leagues, line-up values and positions; plan E variants and the network N of E\* |
| `final_test.py` | rehearsal, freeze, final test |
| `forward.py` | 2026/27 forward test: download, logged predictions, scoring |
| `predict.py` | single-match prediction |
| others | downloads, audits, early single-season checks (`walk_forward*.py`, `verify_all.py`, `calendar_completeness_check.py`) |

## Known limitations

- The form features carry little information: the softmax variants reach their best early-stopping epoch after 1-5
  epochs, and XGBoost and TabPFN on the same 16 features do not beat B.
- One test season (380 matches) has about 15% power for an effect of 0.004 in log loss, so the test result is read
  as effect sizes and intervals together with the 2024/25 fold, not as a significance verdict.
- The Transfermarkt snapshot ends in July 2026, so M1 has no calendar for 2026/27 and falls back to the basic path
  there.
- Segunda results have a single source.
- E\* is post hoc and needs the starting line-up, announced about an hour before kickoff. Team names are mapped to
  Transfermarkt clubs by a majority vote over matches identified by date and score; the map is identity metadata and
  no match's features depend on its own score.
