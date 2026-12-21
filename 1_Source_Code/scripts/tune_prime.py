"""Equal-budget tuning of the four B' variants (plan C: B + both teams' pre-match Elo), as run_variants.py did for B.

configs/variants.json x configs/grid.json -> 4 x 8 specs on B' inputs (plan_c.fold_inputs), each on all 9 walk-forward
folds with 5 seeds. Selection: lowest ensemble log loss on folds 1-8; fold 9 (2024/25) is confirmation; the nested
estimate (fold v uses the config best on folds 1..v-1, folds 2-9) is free of selection bias. 2025/26 and 2026/27 are
never loaded. Writes data/results/tune_prime.json and configs/tuned_specs_prime.json (never overwritten silently;
--overwrite to replace). Predictions are cached under data/results/tune_prime/.
Usage: tune_prime.py [--overwrite]
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib, inspect, itertools, json, sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs'
CACHE = ROOT / 'data' / 'results' / 'tune_prime'
OUT = ROOT / 'data' / 'results' / 'tune_prime.json'
TUNED = CONFIGS / 'tuned_specs_prime.json'
WORKERS = 8

def load_json(p):
    return {k: v for k, v in json.loads(p.read_text(encoding='utf-8')).items() if not k.startswith('_')}

def grid_specs():
    variants, grid = load_json(CONFIGS / 'variants.json'), load_json(CONFIGS / 'grid.json')
    keys = sorted(grid)
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    return variants, configs, {(v, i): {**variants[v], **c} for v in variants for i, c in enumerate(configs)}

def fingerprint(spec):
    import oos, plan_c, train_simple as ts, train_m1 as m1, elo
    from walk_forward import FOLDS
    h = hashlib.sha256(json.dumps({'spec': oos.full_spec(spec), 'seeds': ts.SEEDS, 'folds': FOLDS}, sort_keys=True).encode())
    for fn in (plan_c.elo_inputs, plan_c.fold_inputs, fit_job):
        h.update(inspect.getsource(fn).encode())
    for f in oos.FINGERPRINT_FILES + [ROOT / 'scripts' / 'fitting.py', m1.CTX, elo.ELO]:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]

def fit_job(args):
    """One spec on one fold: (spec json, fold index, per-seed probabilities (seeds, n, 3))."""
    spec_json, fi = args
    import oos, fitting, plan_c
    from walk_forward import FOLDS
    s = oos.full_spec(json.loads(spec_json))
    return spec_json, fi, fitting.fit_seeds(s, *plan_c.fold_inputs(FOLDS[fi], s))[0]

def _init():
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parent))

def predictions(specs):
    """{spec json: probs (seeds, N, 3)} for every spec, training what is not cached (in parallel)."""
    from walk_forward import FOLDS
    CACHE.mkdir(parents=True, exist_ok=True)
    keys = {json.dumps(s, sort_keys=True): s for s in specs}
    path = {k: CACHE / f'{fingerprint(s)}.npz' for k, s in keys.items()}
    jobs = [(k, fi) for k in keys if not path[k].exists() for fi in range(len(FOLDS))]
    print(f'{len(keys)} specs, {len(jobs)} fold jobs to train', flush=True)
    if jobs:
        parts = {}
        with ProcessPoolExecutor(WORKERS, initializer=_init) as ex:
            for i, (k, fi, p) in enumerate(ex.map(fit_job, jobs), 1):
                parts[(k, fi)] = p
                if all((k, f) in parts for f in range(len(FOLDS))):
                    np.savez_compressed(path[k], probs=np.concatenate([parts[(k, f)] for f in range(len(FOLDS))], axis=1))
                    print(f'  [{i}/{len(jobs)}] done {k}', flush=True)
    return {k: np.load(path[k])['probs'] for k in keys}

def main():
    import oos, plan_c
    from walk_forward import FOLDS
    from walk_forward_m1 import cluster_ci, fold_t_ci
    from run_variants import two_by_two, nested_pick
    from comparators import nll as NLL
    variants, configs, specs = grid_specs()
    probs = predictions(list(specs.values()))
    ref = oos.run(load_json(CONFIGS / 'tuned_specs.json')['B'], verbose=False)
    y, fold = ref['y'], ref['fold']
    n_f, sel, conf, later = len(FOLDS), fold < len(FOLDS) - 1, fold == len(FOLDS) - 1, fold >= 1
    nll = {k: NLL(probs[json.dumps(s, sort_keys=True)].mean(0), y) for k, s in specs.items()}
    prime = {v: plan_c.PRIME[v] for v in variants}
    table, chosen, nested = {}, {}, {}
    for v in variants:
        keys = [(v, i) for i in range(len(configs))]
        table[prime[v]] = [{'config': configs[i], 'selection_log_loss': float(nll[(v, i)][sel].mean()),
                            'confirmation_log_loss': float(nll[(v, i)][conf].mean())} for _, i in keys]
        chosen[v] = min(keys, key=lambda k: nll[k][sel].mean())
        per_match, picks = nested_pick(keys, nll, fold, n_f)
        nested[v] = {'per_match': per_match, 'picks': [configs[k[1]] for k in picks]}
    tuned = {prime[v]: specs[chosen[v]] for v in variants}
    if TUNED.exists() and '--overwrite' not in sys.argv and load_json(TUNED) != tuned:
        sys.exit(f'{TUNED} exists and this run selects different configs; not overwritten (pass --overwrite)')
    if not TUNED.exists() or '--overwrite' in sys.argv:
        TUNED.write_text(json.dumps({'_note': "B' variants, selected on walk-forward folds 1-8 by tune_prime.py", **tuned},
                                    ensure_ascii=False, indent=2), encoding='utf-8')
    untuned = {v: NLL(plan_c.predictions()[prime[v]].mean(0), y) for v in variants}
    rep = {'protocol': __doc__.strip(), 'grid': configs, 'tuning_table': table, 'selected': tuned, 'summary': {}}
    nb = nested['B']['per_match']
    for v in variants:
        k = chosen[v]
        s = {'config': configs[k[1]], 'selection_folds_log_loss_optimistic': float(nll[k][sel].mean()),
             'confirmation_2024_25_log_loss': float(nll[k][conf].mean()),
             'all_9_folds_log_loss_optimistic': float(nll[k].mean()),
             'nested_folds_2_9_log_loss': float(nested[v]['per_match'][later].mean()), 'nested_picks': nested[v]['picks'],
             'untuned_all_9_folds_log_loss': float(untuned[v].mean()),
             'untuned_folds_2_9_log_loss': float(untuned[v][later].mean())}
        if v != 'B':
            d = nested[v]['per_match'][later] - nb[later]
            s["vs_B'_nested_folds_2_9"] = {'cluster_bootstrap': cluster_ci(d, fold[later]), 'fold_t': fold_t_ci(d, fold[later])}
        rep['summary'][prime[v]] = s
    conf_ll = {v: float(nll[chosen[v]][conf].mean()) for v in variants}
    nest_ll = {v: float(nested[v]['per_match'][later].mean()) for v in variants}
    rep['ablation_2x2'] = {'confirmation_2024_25': {'log_loss': conf_ll, **two_by_two(conf_ll)},
                           'nested_folds_2_9': {'log_loss': nest_ll, **two_by_two(nest_ll)}}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    for name, s in rep['summary'].items():
        line = (f"{name:10s} {s['config']} | nested 2-9 {s['nested_folds_2_9_log_loss']:.4f} (untuned {s['untuned_folds_2_9_log_loss']:.4f})"
                f" | 24/25 {s['confirmation_2024_25_log_loss']:.4f}")
        if "vs_B'_nested_folds_2_9" in s:
            t = s["vs_B'_nested_folds_2_9"]['fold_t']
            line += f" | vs B' {t['mean']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] {t['folds_below_zero']}/8"
        print(line)
    print(json.dumps(rep['ablation_2x2'], indent=1))

if __name__ == '__main__':
    _init()
    main()
