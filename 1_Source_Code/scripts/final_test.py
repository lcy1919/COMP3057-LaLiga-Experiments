"""Freeze the design, then score the held-out test season 2025/26 exactly once.

  final_test.py --dry-run [--tabpfn]   rehearsal one season early: evaluate 2024/25 with models fit on 2013/14-2022/23
                                       and early-stopped on 2023/24. That is walk-forward fold 9, so every model's
                                       predictions must equal the walk-forward caches; the run fails if one does not.
                                       No 2025/26 or 2026/27 row reaches a model or a metric. Writes
                                       data/results/final_dryrun/.
  final_test.py --freeze               write configs/frozen.json (hashes of code, configs, preregistration, data,
                                       weights; the final draw thresholds; seeds). Refuses to replace an existing one.
  final_test.py --final                check every hash in frozen.json, then run the preregistered analysis on
                                       2025/26: B, B+M1, B+M2, B+M1+M2 (H1-H3 with Holm) and all comparators.
                                       Refuses to run twice. Appends the result hash to preregistration.sha256.
  final_test.py --plan-c               afterwards only (addendum 3): the four exploratory B' variants on 2025/26,
                                       written to a separate file. Needs the recorded main result.
  final_test.py --plan-e               after --plan-c only (addendum 4): the final recommended system
                                       E* = 0.5 * N + 0.5 * Dixon-Coles (rolling), N = B'+M2 +V+P+L (plan_e.py), and
                                       H4 (E* vs B, one-sided, its own family). Needs the recorded plan C result.
  final_test.py --dry-run --only-plan-e   the plan E part of the rehearsal alone (N and E* on 2024/25).

Final training (preregistration section 2): fit 2013/14-2023/24, early-stop on 2024/25, 5-seed ensemble, the final
delta of each model from frozen.json. Tests (section 3): paired bootstrap of per-match log-loss differences against
B (10,000 resamples, seed 0), one-sided p, Holm over H1-H3; the same on confirmation data A (walk-forward fold 9)
and a season-stratified interval over both seasons. Everything else is secondary or exploratory.
"""
from pathlib import Path
from importlib.metadata import version
import hashlib, json, sys
import numpy as np
import torch
import oos, fitting, plan_c, plan_e, elo, train_m1 as m1, train_simple as ts, pilot_check as pc
import extra_data as X
import comparators as C
from comparators import nll
from draw_threshold import best_delta, decide
from analysis import confusion, ece, subset_masks, D
from walk_forward import FOLDS, ORDER

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs'
FROZEN = CONFIGS / 'frozen.json'
SHA = CONFIGS / 'preregistration.sha256'
TEST, DRY = '2526', ORDER[-1]                       # the test season; the rehearsal season (2024/25)
MAIN = ['B', 'B+M1', 'B+M2', 'B+M1+M2']
HYPOTHESES = {'H1': 'B+M1', 'H2': 'B+M2', 'H3': 'B+M1+M2'}
SYSTEM = 'B+M1+M2'
PRIME = [plan_c.PRIME[v] for v in MAIN]
N_BOOT = 10000
PLAN_E_TOL = 1e-6
N_NAME, E_STAR, DC_ROLL = f'N: {plan_e.SYSTEM}', 'E*', 'Dixon-Coles (rolling, exploratory)'

# ---------------------------------------------------------------- data for one evaluation season
def allowed(season, eval_season):
    return pc.SEASONS.index(season) <= pc.SEASONS.index(eval_season)

def split(eval_season, val_rows=None):
    """{'fit', 'stop', 'val'} rows for an evaluation season: fit from 2013/14 up to two seasons before it, early-stop
    on the season before it. Rows of later seasons are dropped before anything else sees them. The test season's rows
    are relabelled so that train_simple.make_matrices accepts them; this is the only place that unlocks them.
    val_rows: use these rows as 'val' instead, and do not read the evaluation season at all (predict.py)."""
    i = pc.SEASONS.index(eval_season)
    rows = [r for r in ts.read_rows() if allowed(r['season'], eval_season) and (val_rows is None or r['season'] != eval_season)]
    parts = {'fit': [r for r in rows if r['season'] in pc.SEASONS[1:i - 1]],
             'stop': [r for r in rows if r['season'] == pc.SEASONS[i - 1]],
             'val': [dict(r, split='evaluation') for r in (rows if val_rows is None else val_rows)
                     if val_rows is not None or r['season'] == eval_season]}
    assert not any(r['split'] in ('test', 'forward') for k in ('fit', 'stop') for r in parts[k])
    return parts

def context(path, eval_season):
    return {k: r for k, r in m1.read_context(path).items() if allowed(k[0], eval_season)}

def tuned():
    return {k: v for k, v in json.loads((CONFIGS / 'tuned_specs.json').read_text(encoding='utf-8')).items()
            if not k.startswith('_')}

def selected():
    return json.loads((ROOT / 'data' / 'results' / 'comparators_report.json').read_text(encoding='utf-8'))['selected_configs']

# ---------------------------------------------------------------- models
def run_main(parts, eval_season, keep_models=False):
    """Per-seed probabilities of the four main variants, and their trained models if asked."""
    ctx, out, kept = context(m1.CTX, eval_season), {}, {}
    for name in MAIN:
        spec = oos.full_spec(tuned()[name])
        out[name], _, kept[name] = fitting.fit_seeds(spec, *fitting.inputs(parts, ctx, spec), keep_models=keep_models)
        print('  fitted', name, flush=True)
    return out, kept

def run_prime(parts, eval_season):
    """Per-seed probabilities of the four B' variants (plan C): the main specs with Elo appended to the form inputs."""
    ctx, out = context(m1.CTX, eval_season), {}
    for name in MAIN:
        spec = oos.full_spec(tuned()[name])
        out[plan_c.PRIME[name]] = fitting.fit_seeds(spec, *fitting.inputs(parts, ctx, spec, plan_c.elo_inputs))[0]
        print('  fitted', plan_c.PRIME[name], flush=True)
    return out

def run_comparators(parts, eval_season, tabpfn=True):
    """Per-seed probabilities (seeds or 1, n, 3) of the comparators, with the configurations selected on folds 1-8."""
    sel, out = selected(), {}
    b = oos.full_spec({})
    xs, cs, ys, _ = fitting.inputs(parts, context(m1.CTX, eval_season), b)              # 16-d inputs, undropped context
    out['XGBoost (16-d)'] = C.xgb_predict(xs, ys, sel['xgb16'])
    out['XGBoost (16-d + schedule)'] = C.xgb_predict(C.sched_inputs(xs, cs), ys, sel['xgb_sched'])
    if tabpfn:
        out['TabPFN v2'] = C.tabpfn_predict(xs, ys)
    ms = [m for m in pc.load('SP1') + pc.load('SP2') if allowed(m['season'], eval_season)]   # as C.dc_matches, by season
    out['Dixon-Coles (frozen)'] = C.dc_predict(ms, parts['val'], sel['dc_xi'], False)[None]
    out['Dixon-Coles (rolling, exploratory)'] = C.dc_predict(ms, parts['val'], sel['dc_xi'], True)[None]
    out['Elo + logistic regression'] = C.elo_lr_predict(parts, elo.ratings(eval_season))[None]
    spec = C.elo_encoder_spec()
    elo.check(spec)
    spec = oos.full_spec(spec)
    out['Elo encoder (B + Elo via M1)'] = fitting.fit_seeds(spec, *fitting.inputs(parts, context(elo.ELO, eval_season), spec))[0]
    print('  fitted comparators', flush=True)
    return out

def baselines(parts):
    """The two prescribed simple predictors: class shares of the fit + stop seasons, and the majority class."""
    y = np.array([ts.CLASSES.index(r['ftr']) for k in ('fit', 'stop') for r in parts[k]])
    freq = np.tile(np.bincount(y, minlength=3) / len(y), (len(parts['val']), 1))
    return {'Majority': np.eye(3)[freq.argmax(1)], 'Frequency': freq}

def extension_changes(F, W, added):
    """Fields in which feature table F (W plus La Liga season `added`) differs from W on W's rows; [] if none."""
    old = ~((F['code'] == 'SP1') & (F['season'] == added))
    if set(F) != set(W) or old.sum() != len(W['y']):
        return ['<rows or fields do not line up>']
    same = lambda f, w: np.array_equal(f, w, equal_nan=True) if w.dtype.kind == 'f' else np.array_equal(f, w)
    return [k for k, w in W.items() if not same(F[k][old], w)]

def run_plan_e(parts, eval_season, keep_models=False):
    """Per-seed probabilities of N (addendum 4) for parts['val'], its epochs per seed and (if asked) its models. Fit
    on La Liga up to two seasons before eval_season plus the other leagues up to the season before, early-stopped on
    the season before (plan_e.matrices). For the test season the feature table is rebuilt up to 2025/26; its rows up
    to 2024/25 must equal the walk-forward table's, so adding the season changed no earlier row (rehearsed one
    season early by the dry run)."""
    F = plan_e.features(max(eval_season, plan_e.LAST, key=pc.SEASONS.index))
    if eval_season != plan_e.LAST:
        bad = extension_changes(F, plan_e.features(plan_e.LAST), eval_season)
        if bad:
            sys.exit(f'plan E features of rows up to {plan_e.LAST} changed when {eval_season} was added: {bad}')
    keys = [(r['date'], r['home'], r['away']) for r in parts['val']]
    assert plan_e.val_keys(F, eval_season) == keys, 'plan E rows are not the evaluation rows in the same order'
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                    # as plan_e.run's workers: another thread count rounds differently
    try:
        probs, epochs, models = plan_e.fit_fold(plan_e.SYSTEM, F, eval_season, keep_models)
    finally:
        torch.set_num_threads(threads)
    print('  fitted', N_NAME, flush=True)
    return probs, epochs, models

def e_star(n_probs, dc_probs):
    """E* (addendum 4): fixed-weight average of N's ensemble and Dixon-Coles (rolling)."""
    return plan_e.WEIGHT * n_probs + (1 - plan_e.WEIGHT) * dc_probs

# ---------------------------------------------------------------- walk-forward references (no test data involved)
def walk_forward_probs(prime=False, tabpfn=True, with_plan_e=False):
    """Ensemble out-of-sample walk-forward probabilities of every model, read from the caches (nothing is refit).
    with_plan_e: also N and E* (addendum 4), from plan_e.REFERENCE."""
    sel = selected()
    idx = lambda cfg: C.XGB_GRID.index(cfg)
    P = {k: oos.run(s, verbose=False)['probs'] for k, s in tuned().items()}
    P.update({'XGBoost (16-d)': C.load_cached(f"xgb16_c{idx(sel['xgb16'])}"),
              'XGBoost (16-d + schedule)': C.load_cached(f"xgbsched_c{idx(sel['xgb_sched'])}"),
              'Dixon-Coles (frozen)': C.load_cached(f"dc_frozen_xi{sel['dc_xi']}"),
              'Dixon-Coles (rolling, exploratory)': C.load_cached(f"dc_rolling_xi{sel['dc_xi']}"),
              'Elo + logistic regression': C.load_cached('elo'),
              'Elo encoder (B + Elo via M1)': elo.run(C.elo_encoder_spec(), verbose=False)['probs']})
    if tabpfn:
        P['TabPFN v2'] = C.load_cached('tabpfn')
    if prime:
        P.update(plan_c.predictions())
    if with_plan_e:
        P[N_NAME] = plan_e.reference_probs()
        P[E_STAR] = e_star(P[N_NAME].mean(0), P[DC_ROLL].mean(0))[None]
    return P

def walk_forward_labels():
    r = oos.run(tuned()['B'], verbose=False)
    return r['y'], r['fold']

def final_deltas():
    """Final draw threshold of every model: chosen on all 9 folds of its out-of-sample ensemble predictions."""
    y, _ = walk_forward_labels()
    return {k: best_delta(p.mean(0), y)[0] for k, p in walk_forward_probs(prime=True, with_plan_e=True).items()}

def rehearsal_deltas(models):
    """For the dry run: the delta chosen on folds 1-8 only (the sequential delta of fold 9)."""
    y, fold = walk_forward_labels()
    P = walk_forward_probs(prime=True, tabpfn='TabPFN v2' in models, with_plan_e=bool({N_NAME, E_STAR} & set(models)))
    return {k: best_delta(P[k].mean(0)[fold < fold.max()], y[fold < fold.max()])[0] for k in models}

# ---------------------------------------------------------------- statistics
def paired_bootstrap(d, strata=None, n=N_BOOT, seed=0):
    """Mean of per-match differences, 95% interval and one-sided p (share of resampled means >= 0, i.e. no
    improvement). With `strata`, matches are resampled within each stratum (season)."""
    rng = np.random.default_rng(seed)
    groups = [np.arange(len(d))] if strata is None else [np.flatnonzero(strata == s) for s in np.unique(strata)]
    boot = sum(d[g][rng.integers(0, len(g), (n, len(g)))].sum(1) for g in groups) / len(d)
    return {'mean': float(d.mean()), 'ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            'p_one_sided': float((boot >= 0).mean())}

def holm(p):
    """Holm step-down adjusted p-values for a dict of raw p-values."""
    order = sorted(p, key=p.get)
    adj, running = {}, 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[k]))
        adj[k] = running
    return adj

def scores(pred, y):
    m = ts.metrics(np.eye(3)[pred], y)
    return {'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'], 'recall': m['recall'],
            'predicted_share': m['predicted_share'], 'confusion_true_rows_HDA': confusion(pred, y).tolist()}

def evaluate(P, y, deltas, rows, ctx, base='B', system=SYSTEM):
    """Report for ensemble probabilities P {model: (n, 3)}: course-required metrics with and without the draw rule,
    paired differences against `base`, the two halves of the season, exploratory subsets and error examples."""
    ll = {k: nll(p, y) for k, p in P.items()}
    hit = {k: (p.argmax(1) == y).astype(float) for k, p in P.items()}
    masks = subset_masks(rows, ctx, y)
    rep = {'n': int(len(y)), 'class_share_HDA': (np.bincount(y, minlength=3) / len(y)).tolist(), 'models': {}}
    for k, p in P.items():
        m = ts.metrics(p, y)
        e = {'log_loss': m['log_loss'], 'brier': m['brier'], 'argmax': scores(p.argmax(1), y),
             'ece_pD': {'equal_width': ece(p[:, D], (y == D).astype(float)),
                        'equal_freq': ece(p[:, D], (y == D).astype(float), equal_freq=True)}}
        if k in deltas:                                              # the simple baselines take no draw rule
            e['draw_rule'] = {'delta': deltas[k], **scores(decide(p, deltas[k]), y)}
        if k != base and base in P:
            e[f'vs {base}'] = {'log_loss': paired_bootstrap(ll[k] - ll[base]), 'accuracy': paired_bootstrap(hit[k] - hit[base])}
        e['by_subset_log_loss'] = {s: float(ll[k][mk].mean()) for s, mk in masks.items() if mk.any()}
        if k != base and base in P:
            e[f'by_subset_log_loss_vs {base}'] = {s: paired_bootstrap((ll[k] - ll[base])[mk]) for s, mk in masks.items() if mk.any()}
        rep['models'][k] = e
    rep['subset_sizes'] = {s: int(mk.sum()) for s, mk in masks.items()}
    if system in P:
        p = P[system]
        wrong = np.flatnonzero(p.argmax(1) != y)
        rep['error_examples'] = [
            {'date': rows[i]['date'], 'home': rows[i]['home'], 'away': rows[i]['away'],
             'score': f"{rows[i]['fthg']}-{rows[i]['ftag']}", 'result': ts.CLASSES[y[i]], 'predicted': ts.CLASSES[p[i].argmax()],
             'p_HDA': [round(float(q), 3) for q in p[i]], f'{base}_p_HDA': [round(float(q), 3) for q in P[base][i]]}
            for i in wrong[np.argsort(p[wrong, y[wrong]])][:10]]
    return rep

def hypothesis_tests(P, y, deltas):
    """H1-H3 on the evaluated season, on confirmation data A (walk-forward fold 9, cached) and on both seasons."""
    wy, wfold = walk_forward_labels()
    conf = wfold == wfold.max()
    W = {k: oos.run(tuned()[k], verbose=False)['probs'].mean(0)[conf] for k in MAIN}
    out, raw = {}, {}
    for h, k in HYPOTHESES.items():
        d_test, d_conf = nll(P[k], y) - nll(P['B'], y), nll(W[k], wy[conf]) - nll(W['B'], wy[conf])
        both = np.concatenate([d_test, d_conf])
        out[h] = {'variant': k, 'test_2025_26': paired_bootstrap(d_test), 'confirmation_A_2024_25': paired_bootstrap(d_conf),
                  'same_direction': bool(np.sign(d_test.mean()) == np.sign(d_conf.mean())),
                  'both_seasons_stratified': paired_bootstrap(both, np.repeat([0, 1], [len(d_test), len(d_conf)]))}
        raw[h] = out[h]['test_2025_26']['p_one_sided']
    for h, p in holm(raw).items():
        out[h]['test_2025_26']['p_holm'] = p
    # M2 secondary hypotheses (not in the Holm family): calibration of P(D), and draw recall under each model's delta
    hit = (y == D).astype(float)
    out['M2_secondary'] = {k: {'ece_pD_minus_B': {w: ece(P[k][:, D], hit, equal_freq=f) - ece(P['B'][:, D], hit, equal_freq=f)
                                                  for w, f in (('equal_width', False), ('equal_freq', True))},
                               'draw_recall_with_delta': float((decide(P[k], deltas[k])[y == D] == D).mean()),
                               'draw_recall_with_delta_B': float((decide(P['B'], deltas['B'])[y == D] == D).mean())}
                           for k in ('B+M2', 'B+M1+M2')}
    return out

def figures(rep, out_dir, title):
    """Forest plot of log-loss differences against B, and confusion matrices of B and the system."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [k for k, e in rep['models'].items() if 'vs B' in e]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(names) + 1.4))
    for i, k in enumerate(reversed(names)):
        v = rep['models'][k]['vs B']['log_loss']
        ax.plot(v['ci95'], [i, i], color='C0' if k in MAIN else '0.45', lw=2)
        ax.plot(v['mean'], i, 'o', color='C0' if k in MAIN else '0.45')
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(range(len(names)), list(reversed(names)), fontsize=8)
    ax.set_xlabel('log loss minus B (95% paired bootstrap interval; left of 0 is better)')
    ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(out_dir / 'log_loss_vs_B.png', dpi=200); plt.close(fig)

    shown = [(k, mode) for k in ('B', SYSTEM) if k in rep['models'] for mode in ('argmax', 'draw_rule')]
    fig, axes = plt.subplots(1, len(shown), figsize=(3.4 * len(shown), 3.5))
    for ax, (k, mode) in zip(np.atleast_1d(axes), shown):
        cm = np.array(rep['models'][k][mode]['confusion_true_rows_HDA'])
        ax.imshow(cm, cmap='Blues')
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
        ax.set_xticks(range(3), ts.CLASSES); ax.set_yticks(range(3), ts.CLASSES)
        ax.set_xlabel('predicted'); ax.set_ylabel('true')
        ax.set_title(f"{k}, {'argmax' if mode == 'argmax' else 'draw rule'}", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(out_dir / 'confusion.png', dpi=200); plt.close(fig)

# ---------------------------------------------------------------- freeze
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def rel(path):
    return Path(path).relative_to(ROOT).as_posix()

def hashed_files():
    """Every file whose content is frozen (addendum 2 section 5, items 1-3, 5, 6; addendum 3 section 5)."""
    files = sorted((ROOT / 'scripts').glob('*.py')) + [ROOT / 'requirements.txt']                              # 1
    files += sorted(CONFIGS.glob('preregistration*.md'))                                                        # 2
    files += [CONFIGS / f for f in ('tuned_specs.json', 'variants.json', 'grid.json')]                          # 3
    files += [m1.CTX, elo.ELO, ts.FEATS]                                                                        # 5
    files += sorted((ROOT / 'data' / 'raw' / 'football_data_manual').glob('*.csv')) + C.raw_files(TEST)  # 6
    files += [C.TABPFN_CKPT, ROOT / 'data' / 'results' / 'plan_c.json', ROOT / 'data' / 'results' / 'comparators_report.json']
    files += [CONFIGS / 'tuned_specs_prime.json'] + plan_e.reference_files()                                  # addendum 4
    files += sorted(X.OTHER.glob('*')) + [X.VALUES, X.VALUES.parent / 'players.csv.gz', X.VALUES.parent / 'download_audit.json',
                                          X.GAMES, X.LINEUPS, X.APPEARANCES]
    return files

def build_frozen():
    return {'_note': 'written by final_test.py --freeze; final_test.py --final refuses to run if any hash differs',
            'files_sha256': {rel(f): sha(f) for f in hashed_files()},
            'configs': {f: json.loads((CONFIGS / f).read_text(encoding='utf-8'))
                        for f in ('tuned_specs.json', 'variants.json', 'grid.json', 'tuned_specs_prime.json')},
            'plan_e': plan_e_settings(),
            'selected_comparator_configs': selected(),
            'final_delta': final_deltas(),                                                                     # 4
            'elo': {'K': elo.ELO_K, 'home_advantage': elo.ELO_HOME, 'season_carry': elo.ELO_CARRY},             # 5
            'seeds': ts.SEEDS,                                                                                 # 7
            'seasons': {'fit': pc.SEASONS[1:pc.SEASONS.index(TEST) - 1], 'early_stop': ORDER[-1], 'test': TEST},
            'versions': {'python': sys.version.split()[0],
                         **{l: version(l) for l in ('torch', 'numpy', 'scikit-learn', 'xgboost', 'tabpfn', 'scipy')}}}

def plan_e_settings():
    return {'system': plan_e.SYSTEM, 'weight': plan_e.WEIGHT, 'clip_sd': plan_e.CLIP, 'reference_run': rel(plan_e.REFERENCE)}

def frozen_mismatches(frozen):
    """Paths whose current content differs from frozen.json, files added to scripts/ since, and changed settings."""
    now = {rel(f): sha(f) for f in hashed_files()}
    bad = [f'{p}: {"missing" if p not in now else "changed"}' for p, h in frozen['files_sha256'].items() if now.get(p) != h]
    bad += [f'{p}: not in frozen.json' for p in now if p not in frozen['files_sha256']]
    if frozen['seeds'] != ts.SEEDS:
        bad.append('seeds changed')
    if frozen['elo'] != {'K': elo.ELO_K, 'home_advantage': elo.ELO_HOME, 'season_carry': elo.ELO_CARRY}:
        bad.append('Elo settings changed')
    if frozen.get('plan_e') != plan_e_settings():
        bad.append('plan E settings changed')
    return bad

def load_frozen():
    if not FROZEN.exists():
        sys.exit('configs/frozen.json does not exist; run final_test.py --freeze first')
    frozen = json.loads(FROZEN.read_text(encoding='utf-8'))
    bad = frozen_mismatches(frozen)
    if bad:
        sys.exit('frozen.json does not match the project; refusing to touch the test set:\n  ' + '\n  '.join(bad))
    return frozen

def recorded(path):
    """True if `path`'s current hash is recorded in preregistration.sha256."""
    return f'{sha(path)} *{rel(path)}' in SHA.read_text(encoding='utf-8').splitlines()

def record(path):
    with open(SHA, 'a', encoding='utf-8', newline='\n') as f:
        f.write(f'{sha(path)} *{rel(path)}\n')

# ---------------------------------------------------------------- commands
def write(out_dir, name, rep, probs):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f'{name}_predictions.npz', **{k: p for k, p in probs.items()})
    (out_dir / f'{name}.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')

def summary(rep):
    print(f"\n{'model':38s} logloss  acc    F1(arg) F1(delta) D-recall(delta) | LL vs B [95%]")
    for k, e in rep['models'].items():
        dr, vs = e.get('draw_rule'), e.get('vs B')
        print(f"{k:38s} {e['log_loss']:.4f}  {e['argmax']['accuracy']:.3f}  {e['argmax']['macro_f1']:.3f}   "
              + (f"{dr['macro_f1']:.3f}     {dr['recall']['D']:.3f}          " if dr else ' ' * 26)
              + (f"| {vs['log_loss']['mean']:+.4f} [{vs['log_loss']['ci95'][0]:+.4f}, {vs['log_loss']['ci95'][1]:+.4f}]" if vs else '|'))

def dry_run_plan_e(out_dir):
    """Rehearsal of addendum 4 on 2024/25: N through the final path must reproduce walk-forward fold 9, and so must
    Dixon-Coles (rolling). The test run's extension check (a table rebuilt one season further must leave the earlier
    rows unchanged) is rehearsed here by extending the table up to 2023/24 by 2024/25. Returns the largest absolute
    difference (infinite if the extension check fails)."""
    parts = split(DRY)
    y = np.array([ts.CLASSES.index(r['ftr']) for r in parts['val']])
    wy, wfold = walk_forward_labels()
    conf = wfold == wfold.max()
    assert (wy[conf] == y).all()
    ext = extension_changes(plan_e.features(DRY), plan_e.features(pc.SEASONS[pc.SEASONS.index(DRY) - 1]), DRY)
    print('plan E extension check (2023/24 table + 2024/25):', 'OK' if not ext else f'changed {ext}', flush=True)
    probs, epochs, _ = run_plan_e(parts, DRY)
    worst = float(np.abs(probs - plan_e.reference_probs()[:, conf]).max())
    ms = [m for m in pc.load('SP1') + pc.load('SP2') if allowed(m['season'], DRY)]
    dc = C.dc_predict(ms, parts['val'], selected()['dc_xi'], True)
    dc_worst = float(np.abs(dc - C.load_cached(f"dc_rolling_xi{selected()['dc_xi']}").mean(0)[conf]).max())
    P = {'B': oos.run(tuned()['B'], verbose=False)['probs'].mean(0)[conf], DC_ROLL: dc, N_NAME: probs.mean(0)}
    P[E_STAR] = e_star(P[N_NAME], dc)
    rep = {'mode': 'plan E dry run on 2024/25 (walk-forward fold 9); no 2025/26 or 2026/27 row reached a model or a metric',
           'max_abs_diff_vs_reference': {N_NAME: worst, DC_ROLL: dc_worst}, 'extension_check_changed_fields': ext,
           'epochs': {N_NAME: epochs},
           'H4_rehearsal_only': paired_bootstrap(nll(P[E_STAR], y) - nll(P['B'], y)),
           **evaluate(P, y, rehearsal_deltas(list(P)), parts['val'], context(m1.CTX, DRY), system=E_STAR)}
    write(out_dir, 'dry_run_plan_e', rep, P)
    summary(rep)
    print(f'\nmax |dry run - reference|: {N_NAME} {worst:.2e}, {DC_ROLL} {dc_worst:.2e}; epochs {epochs}')
    return float('inf') if ext else max(worst, dc_worst)

def dry_run(tabpfn, only_plan_e=False):
    out_dir = ROOT / 'data' / 'results' / 'final_dryrun'
    if only_plan_e:
        if dry_run_plan_e(out_dir) > PLAN_E_TOL:
            sys.exit('PLAN E DRY RUN FAILED: N or Dixon-Coles (rolling) differs from its walk-forward reference')
        print('\nplan E dry run OK')
        return
    parts = split(DRY)
    assert all(allowed(r['season'], DRY) for p in parts.values() for r in p)
    y = np.array([ts.CLASSES.index(r['ftr']) for r in parts['val']])
    seeds = {**run_main(parts, DRY)[0], **run_comparators(parts, DRY, tabpfn), **run_prime(parts, DRY)}
    # every prediction must equal walk-forward fold 9 from the caches
    wy, wfold = walk_forward_labels()
    conf = wfold == wfold.max()
    assert (wy[conf] == y).all()
    ref = walk_forward_probs(prime=True, tabpfn=tabpfn)
    worst = {k: float(np.abs(p - ref[k][:, conf]).max()) for k, p in seeds.items()}
    print('\nmax |dry run - walk-forward cache| per model:')
    for k, v in worst.items():
        print(f'  {k:38s} {v:.2e}')
    deltas = rehearsal_deltas(list(seeds))
    P = {**baselines(parts), **{k: p.mean(0) for k, p in seeds.items()}}
    rep = {'mode': 'dry run on 2024/25 (walk-forward fold 9); no 2025/26 or 2026/27 row reached a model or a metric',
           'max_abs_diff_vs_walk_forward_cache': worst,
           **evaluate(P, y, deltas, parts['val'], context(m1.CTX, DRY))}
    rep['hypotheses_rehearsal_only'] = {h: paired_bootstrap(nll(P[k], y) - nll(P['B'], y)) for h, k in HYPOTHESES.items()}
    write(out_dir, 'dry_run', rep, P)
    figures(rep, out_dir, 'Dry run: 2024/25 (walk-forward fold 9)')
    summary(rep)
    worst_e = dry_run_plan_e(out_dir)                                # after the main checks, so they are always reported
    if max(worst.values()) > 1e-6 or worst_e > PLAN_E_TOL:
        sys.exit('DRY RUN FAILED: predictions differ from the walk-forward caches')
    print('\ndry run OK: every model reproduces its walk-forward fold-9 predictions')

def freeze():
    if FROZEN.exists():
        sys.exit('configs/frozen.json already exists; the design is frozen (delete it by hand only if nothing was run)')
    FROZEN.write_text(json.dumps(build_frozen(), ensure_ascii=False, indent=1), encoding='utf-8')
    record(FROZEN)
    print('wrote', rel(FROZEN), 'and recorded its hash in', rel(SHA))

def final():
    out_dir = ROOT / 'data' / 'results' / 'final'
    if (out_dir / 'main_test.json').exists():
        sys.exit('the test set has already been scored (data/results/final/main_test.json exists); it is run once')
    frozen = load_frozen()
    parts = split(TEST)
    y = np.array([ts.CLASSES.index(r['ftr']) for r in parts['val']])
    main, kept = run_main(parts, TEST, keep_models=True)
    seeds = {**main, **run_comparators(parts, TEST)}
    P = {**baselines(parts), **{k: p.mean(0) for k, p in seeds.items()}}
    deltas = frozen['final_delta']
    rep = {'mode': 'final test 2025/26, preregistered analysis', 'frozen_sha256': sha(FROZEN),
           'hypotheses': hypothesis_tests(P, y, deltas),
           'per_seed_log_loss': {k: [float(nll(q, y).mean()) for q in p] for k, p in seeds.items()},
           **evaluate(P, y, deltas, parts['val'], context(m1.CTX, TEST))}
    write(out_dir, 'main_test', rep, P)
    record(out_dir / 'main_test.json')
    (out_dir / 'models').mkdir(exist_ok=True)
    for name, ms in kept.items():                                    # the frozen system, for the forward predictions
        for seed, model in zip(ts.SEEDS, ms):
            torch.save(model.state_dict(), out_dir / 'models' / f"{name.replace('+', '_')}_seed{seed}.pt")
    figures(rep, out_dir, 'Test season 2025/26')
    summary(rep)
    print('\nH1-H3 (log loss minus B on 2025/26; one-sided p, Holm):')
    for h in HYPOTHESES:
        t = rep['hypotheses'][h]['test_2025_26']
        print(f"  {h} {rep['hypotheses'][h]['variant']:9s} {t['mean']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] "
              f"p {t['p_one_sided']:.3f} Holm {t['p_holm']:.3f} | same direction as 2024/25: {rep['hypotheses'][h]['same_direction']}")

def plan_c_test():
    out_dir = ROOT / 'data' / 'results' / 'final'
    main_json = out_dir / 'main_test.json'
    if not main_json.exists() or not recorded(main_json):
        sys.exit('addendum 3: the preregistered analysis must be finished and its result hash recorded first (--final)')
    if (out_dir / 'plan_c_test.json').exists():
        sys.exit('plan C has already been scored on the test set')
    frozen = load_frozen()
    parts = split(TEST)
    y = np.array([ts.CLASSES.index(r['ftr']) for r in parts['val']])
    done = np.load(out_dir / 'main_test_predictions.npz')
    P = {k: done[k] for k in ('B', 'Dixon-Coles (frozen)')}
    P.update({k: p.mean(0) for k, p in run_prime(parts, TEST).items()})
    deltas = frozen['final_delta']
    ll = {k: nll(p, y) for k, p in P.items()}
    cmp = lambda a, b: paired_bootstrap(ll[a] - ll[b])
    b, b1, b2, b12 = (ll[k] for k in PRIME)
    rep = {'mode': 'final test 2025/26, plan C: post hoc and exploratory (addendum 3); effects and intervals only',
           'main_result_sha256': sha(main_json),
           'fixed_comparisons_log_loss': {
               "B' - B": cmp("B'", 'B'), "B'+M1 - B'": cmp("B'+M1", "B'"), "B'+M2 - B'": cmp("B'+M2", "B'"),
               "B'+M1+M2 - B'": cmp("B'+M1+M2", "B'"), "B'+M2 - Dixon-Coles (frozen)": cmp("B'+M2", 'Dixon-Coles (frozen)'),
               'M1 main effect': paired_bootstrap(((b1 - b) + (b12 - b2)) / 2),
               'M2 main effect': paired_bootstrap(((b2 - b) + (b12 - b1)) / 2),
               'interaction': paired_bootstrap((b12 - b2) - (b1 - b))},
           **evaluate(P, y, deltas, parts['val'], context(m1.CTX, TEST), base="B'", system="B'+M1+M2")}
    for c in rep['fixed_comparisons_log_loss'].values():
        del c['p_one_sided']                                         # exploratory: no significance statements
    write(out_dir, 'plan_c_test', rep, P)
    record(out_dir / 'plan_c_test.json')
    summary({'models': {k: {**e, 'vs B': e.get("vs B'")} for k, e in rep['models'].items()}})

def plan_e_test():
    out_dir = ROOT / 'data' / 'results' / 'final'
    plan_c_json = out_dir / 'plan_c_test.json'
    if not plan_c_json.exists() or not recorded(plan_c_json):
        sys.exit('addendum 4: plan C must be scored and its result hash recorded first (--plan-c)')
    if (out_dir / 'plan_e_test.json').exists():
        sys.exit('plan E has already been scored on the test set')
    frozen = load_frozen()
    parts = split(TEST)
    y = np.array([ts.CLASSES.index(r['ftr']) for r in parts['val']])
    main, prime = np.load(out_dir / 'main_test_predictions.npz'), np.load(out_dir / 'plan_c_test_predictions.npz')
    probs, epochs, models = run_plan_e(parts, TEST, keep_models=True)
    P = {'B': main['B'], DC_ROLL: main[DC_ROLL], "B'+M2": prime["B'+M2"], N_NAME: probs.mean(0)}
    P[E_STAR] = e_star(P[N_NAME], P[DC_ROLL])
    ll = {k: nll(p, y) for k, p in P.items()}
    cmp = lambda a, b: {k: v for k, v in paired_bootstrap(ll[a] - ll[b]).items() if k != 'p_one_sided'}
    wy, wfold = walk_forward_labels()
    conf = wfold == wfold.max()
    W = walk_forward_probs(tabpfn=False, with_plan_e=True)
    d_test, d_conf = ll[E_STAR] - ll['B'], nll(W[E_STAR].mean(0)[conf], wy[conf]) - nll(W['B'].mean(0)[conf], wy[conf])
    rep = {'mode': 'final test 2025/26, plan E (addendum 4): E* is the final recommended system, selected post hoc on '
                   'walk-forward; H4 is its one preregistered test (its own family, not in the Holm correction)',
           'plan_c_result_sha256': sha(plan_c_json), 'epochs': {N_NAME: epochs}, 'diverged_seeds': int(sum(e < 0 for e in epochs)),
           'H4': {'test_2025_26': paired_bootstrap(d_test), 'confirmation_A_2024_25': paired_bootstrap(d_conf),
                  'same_direction': bool(np.sign(d_test.mean()) == np.sign(d_conf.mean())), 'alpha_one_sided': 0.05},
           'fixed_comparisons_log_loss': {f'{E_STAR} - {DC_ROLL}': cmp(E_STAR, DC_ROLL), f'{E_STAR} - {N_NAME}': cmp(E_STAR, N_NAME),
                                          f"{N_NAME} - B'+M2": cmp(N_NAME, "B'+M2"), f"{E_STAR} - B'+M2": cmp(E_STAR, "B'+M2")},
           **evaluate(P, y, frozen['final_delta'], parts['val'], context(m1.CTX, TEST), system=E_STAR)}
    write(out_dir, 'plan_e_test', rep, P)
    record(out_dir / 'plan_e_test.json')
    (out_dir / 'models').mkdir(exist_ok=True)
    for seed, model in zip([s for s, e in zip(ts.SEEDS, epochs) if e >= 0], models):     # the scored N, for E* predictions
        torch.save(model.state_dict(), out_dir / 'models' / f'plan_e_{plan_e.tag(plan_e.SYSTEM)}_seed{seed}.pt')
    summary(rep)
    t = rep['H4']['test_2025_26']
    print(f"\nH4 E* - B on 2025/26: {t['mean']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] p {t['p_one_sided']:.3f} "
          f"| same direction as 2024/25: {rep['H4']['same_direction']}")

if __name__ == '__main__':
    torch.set_num_threads(8)
    modes = [a for a in sys.argv[1:] if a in ('--dry-run', '--freeze', '--final', '--plan-c', '--plan-e')]
    if len(modes) != 1:
        sys.exit(__doc__)
    {'--dry-run': lambda: dry_run('--tabpfn' in sys.argv, '--only-plan-e' in sys.argv), '--freeze': freeze,
     '--final': final, '--plan-c': plan_c_test, '--plan-e': plan_e_test}[modes[0]]()
