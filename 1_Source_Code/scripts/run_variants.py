"""Phase 3: equal-budget tuning of the four main variants and the 2x2 module ablation (walk-forward only).

configs/variants.json x configs/grid.json -> 4 x 8 specs, each run on all 9 walk-forward folds with 5 seeds (oos.run,
cached by fingerprint). Data roles follow configs/preregistration.md:
  selection    folds 1-8 (2016/17-2023/24): pick, per variant, the config with the lowest ensemble log loss
  confirmation fold 9 (2024/25): report the selected configs (never used for selection)
  nested       fold v uses the config that was best on folds 1..v-1 (folds 2-9): an estimate free of selection bias
Writes data/results/tuning_2026-11-03.json and configs/tuned_specs.json. An existing tuned_specs.json is never
replaced: a rerun that selects different configs stops instead (--overwrite to replace it on purpose).
2025/26 and 2026/27 are never loaded.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import itertools, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs'
OUT = ROOT / 'data' / 'results' / 'tuning_2026-11-03.json'
TUNED = CONFIGS / 'tuned_specs.json'
WORKERS, THREADS = 8, 2

def load_json(p):
    return {k: v for k, v in json.loads(p.read_text(encoding='utf-8')).items() if not k.startswith('_')}

def specs():
    variants, grid = load_json(CONFIGS / 'variants.json'), load_json(CONFIGS / 'grid.json')
    keys = sorted(grid)
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    return variants, configs

def _init():
    import torch
    torch.set_num_threads(THREADS)

def _job(spec):
    import oos, models
    try:
        oos.run(spec, verbose=False)
        return json.dumps(spec, sort_keys=True), None
    except models.Diverged as e:
        return json.dumps(spec, sort_keys=True), str(e)

def two_by_two(ll):
    """2x2 ablation on log loss (lower is better): each module's main effect averaged over the other, and the
    interaction. `ll` maps the four main variants to a log loss."""
    m1 = ((ll['B+M1'] - ll['B']) + (ll['B+M1+M2'] - ll['B+M2'])) / 2
    m2 = ((ll['B+M2'] - ll['B']) + (ll['B+M1+M2'] - ll['B+M1'])) / 2
    inter = (ll['B+M1+M2'] - ll['B+M2']) - (ll['B+M1'] - ll['B'])
    return {'M1_main_effect': m1, 'M2_main_effect': m2, 'interaction': inter}

def nested_pick(keys, nll, fold, n_folds):
    """Selection-free estimate: fold f >= 1 uses the candidate with the lowest mean log loss over folds 0..f-1
    (weighted by matches). Returns the per-match log loss (fold 0 left as NaN) and the candidate picked per fold."""
    per_match, picks = np.full(len(fold), np.nan), []
    for f in range(1, n_folds):
        k = min(keys, key=lambda kk: nll[kk][fold < f].mean())
        picks.append(k); per_match[fold == f] = nll[k][fold == f]
    return per_match, picks

def compute_all(all_specs):
    """Train every uncached spec in parallel worker processes (each fills the oos cache)."""
    import oos
    todo = [s for s in all_specs if not (oos.CACHE / f'{oos.fingerprint(s)}.npz').exists()]
    diverged = {}
    print(f'{len(all_specs)} specs, {len(todo)} to train', flush=True)
    with ProcessPoolExecutor(WORKERS, initializer=_init) as ex:
        for i, (key, err) in enumerate(ex.map(_job, todo), 1):
            print(f'  [{i}/{len(todo)}] {key}' + (f' DIVERGED: {err}' if err else ''), flush=True)
            if err:
                diverged[key] = err
    return diverged

def main():
    import oos
    import train_simple as ts
    from walk_forward import FOLDS
    from walk_forward_m1 import cluster_ci, fold_t_ci, NLL
    variants, configs = specs()
    grid_specs = {(v, i): {**variants[v], **c} for v in variants for i, c in enumerate(configs)}
    diverged = compute_all(list(grid_specs.values()))

    res = {k: oos.run(s, verbose=False) for k, s in grid_specs.items() if json.dumps(s, sort_keys=True) not in diverged}
    for v in variants:
        if not any(k[0] == v for k in res):
            sys.exit(f'every configuration of {v} diverged; nothing to select. Diverged specs: {sorted(diverged)}')
    y, fold = next(iter(res.values()))['y'], next(iter(res.values()))['fold']
    n_f = len(FOLDS)
    sel, conf = fold < n_f - 1, fold == n_f - 1
    nll = {k: NLL(r['probs'].mean(0), y) for k, r in res.items()}             # ensemble per-match log loss

    table, chosen, nested = {}, {}, {}
    for v in variants:
        keys = [(v, i) for i in range(len(configs)) if (v, i) in res]
        table[v] = [{'config': configs[i], 'selection_log_loss': float(nll[(v, i)][sel].mean()),
                     'confirmation_log_loss': float(nll[(v, i)][conf].mean()), 'all_9_folds_log_loss': float(nll[(v, i)].mean()),
                     'epochs_median': float(np.median(res[(v, i)]['epochs']))} for (_, i) in keys]
        best = min(keys, key=lambda k: nll[k][sel].mean())
        chosen[v] = best
        per_match, picks = nested_pick(keys, nll, fold, n_f)
        nested[v] = {'per_match': per_match, 'picks': [configs[k[1]] for k in picks]}

    tuned = {v: grid_specs[chosen[v]] for v in variants}
    # tuned_specs.json is the selection that gets frozen: write it once; a rerun may only confirm it (or --overwrite)
    if TUNED.exists() and '--overwrite' not in sys.argv:
        if load_json(TUNED) != tuned:
            sys.exit(f'{TUNED} exists and this run selects different configs; not overwritten (pass --overwrite).')
    else:
        TUNED.write_text(json.dumps({'_note': 'selected on walk-forward folds 1-8 by run_variants.py (2026-11-03)', **tuned},
                                    ensure_ascii=False, indent=2), encoding='utf-8')

    def match_ci(d, n=10000, seed=0):
        rng = np.random.default_rng(seed)
        boot = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
        return [float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    report = {'checked_date_local': '2026-11-03', 'grid': configs, 'variants': variants, 'diverged': diverged,
              'protocol': __doc__.strip(), 'tuning_table': table,
              'selected': {v: {'config': configs[chosen[v][1]], 'spec': tuned[v]} for v in variants}}
    nb = nested['B']['per_match']
    later = fold >= 1
    summary = {}
    for v in variants:
        k = chosen[v]
        p = res[k]['probs'].mean(0)
        conf_m = ts.metrics(p[conf], y[conf])
        s = {'confirmation_2024_25': {kk: conf_m[kk] for kk in ('accuracy', 'macro_f1', 'log_loss', 'brier')},
             'confirmation_recall': conf_m['recall'],
             'selection_folds_log_loss_optimistic': float(nll[k][sel].mean()),
             'nested_folds_2_9_log_loss': float(nested[v]['per_match'][later].mean()),
             'nested_picks': nested[v]['picks']}
        if v != 'B':
            kb = chosen['B']
            d_conf = nll[k][conf] - nll[kb][conf]
            d_nest = nested[v]['per_match'][later] - nb[later]
            s['vs_B_confirmation_log_loss_diff_match_bootstrap'] = match_ci(d_conf)
            s['vs_B_nested_folds_2_9'] = {'cluster_bootstrap': cluster_ci(d_nest, fold[later]),
                                          'fold_t': fold_t_ci(d_nest, fold[later])}
            d_all = nll[k] - nll[kb]
            s['vs_B_all_9_folds_tuned_optimistic'] = {'cluster_bootstrap': cluster_ci(d_all, fold),
                                                      'fold_t': fold_t_ci(d_all, fold)}
        summary[v] = s
    conf_ll = {v: float(nll[chosen[v]][conf].mean()) for v in variants}
    nest_ll = {v: float(nested[v]['per_match'][later].mean()) for v in variants}
    report['summary'] = summary
    report['ablation_2x2'] = {'confirmation_2024_25': {'log_loss': conf_ll, **two_by_two(conf_ll)},
                              'nested_folds_2_9': {'log_loss': nest_ll, **two_by_two(nest_ll)}}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    for v in variants:
        print(v, 'selected', configs[chosen[v][1]], '| selection LL', round(summary[v]['selection_folds_log_loss_optimistic'], 4),
              '| confirmation', {kk: round(x, 4) for kk, x in summary[v]['confirmation_2024_25'].items()},
              '| nested 2-9 LL', round(summary[v]['nested_folds_2_9_log_loss'], 4))
        if v != 'B':
            print('   vs B: confirmation', [round(x, 4) for x in summary[v]['vs_B_confirmation_log_loss_diff_match_bootstrap']],
                  '| nested fold-t', [round(x, 4) for x in summary[v]['vs_B_nested_folds_2_9']['fold_t']['ci95']],
                  summary[v]['vs_B_nested_folds_2_9']['fold_t']['folds_below_zero'], '/ 8')
    print(json.dumps(report['ablation_2x2'], indent=1))

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
