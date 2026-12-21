"""Phase 4 report: comparators (comparators.py, cached predictions) against the tuned main variants.

Selection on folds 1-8 (XGBoost config per input set, Dixon-Coles xi), confirmation on fold 9 (2024/25).
Paired log-loss differences against the tuned B: season-block bootstrap and fold-level t interval over all 9 folds
(optimistic for XGBoost and Dixon-Coles, whose configuration was selected on folds 1-8) and a match bootstrap on the
confirmation fold. Draw rule as preregistration section 4: sequential delta (fold v chosen on folds 1..v-1) for
every confirmation-fold metric, final delta on all 9 folds (addendum 2, section 2). Never loads 2025/26 or 2026/27.
Writes data/results/comparators_report.json.
"""
from pathlib import Path
import json, sys
import numpy as np
import comparators as C
from comparators import XGB_GRID, labels, nll, select

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'results' / 'comparators_report.json'

def sequential_pred(p, y, fold):
    """Draw-rule predictions where fold f uses the delta chosen on folds 0..f-1 (fold 0: delta 0); also the deltas."""
    from draw_threshold import best_delta, decide
    seq = np.empty(len(y), int); per_fold = []
    for f in range(fold.max() + 1):
        prev, cur = fold < f, fold == f
        d = best_delta(p[prev], y[prev])[0] if prev.any() else 0.0
        per_fold.append(d); seq[cur] = decide(p[cur], d)
    return seq, per_fold

def delta_rule(p, y, fold):
    from draw_threshold import best_delta, summary
    seq, per_fold = sequential_pred(p, y, fold)
    conf = fold == fold.max()
    return {'final_delta': best_delta(p, y)[0], 'sequential_per_fold': per_fold,
            'folds_2_9_sequential': summary(seq[fold > 0], y[fold > 0]),
            'confirmation_2024_25_sequential': summary(seq[conf], y[conf]),
            'confirmation_2024_25_argmax': summary(p[conf].argmax(1), y[conf])}

def match_ci(d, n=10000, seed=0):
    boot = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

def report(models):
    import oos, train_simple as ts
    from walk_forward_m1 import cluster_ci, fold_t_ci
    y, fold = labels()
    tuned = {k: v for k, v in json.loads((ROOT / 'configs' / 'tuned_specs.json').read_text(encoding='utf-8')).items()
             if not k.startswith('_')}
    main = {k: oos.run(s, verbose=False)['probs'] for k, s in tuned.items()}
    assert (oos.run(tuned['B'], verbose=False)['y'] == y).all()
    chosen = {'xgb16': select({k: p for k, p in models.items() if k.startswith('xgb16_')}, y, fold),
              'xgb_sched': select({k: p for k, p in models.items() if k.startswith('xgbsched_')}, y, fold),
              'dc_frozen': select({k: p for k, p in models.items() if k.startswith('dc_frozen')}, y, fold)}
    final = {**main, 'XGBoost (16-d)': models[chosen['xgb16']], 'XGBoost (16-d + schedule)': models[chosen['xgb_sched']],
             'TabPFN v2': models['tabpfn'], 'Dixon-Coles (frozen)': models[chosen['dc_frozen']],
             'Dixon-Coles (rolling, exploratory)': next(p for k, p in models.items() if k.startswith('dc_rolling')),
             'Elo + logistic regression': models['elo'], 'Elo encoder (B + Elo via M1)': models['elo_encoder']}
    base = nll(main['B'].mean(0), y)
    conf, sel = fold == fold.max(), fold < fold.max()
    rep = {'protocol': C.__doc__.strip() + '\n\n' + __doc__.strip(), 'n': int(len(y)), 'selected_configs': {
        'xgb16': XGB_GRID[int(chosen['xgb16'].split('_c')[1])], 'xgb_sched': XGB_GRID[int(chosen['xgb_sched'].split('_c')[1])],
        'dc_xi': float(chosen['dc_frozen'].split('xi')[1])},
        'selection_tables': {pre: {k: float(nll(p.mean(0), y)[sel].mean()) for k, p in models.items() if k.startswith(pre)}
                             for pre in ('xgb16_', 'xgbsched_', 'dc_frozen')}, 'models': {}}
    for name, probs in final.items():
        p = probs.mean(0); d = nll(p, y) - base
        m_all, m_conf = ts.metrics(p, y), ts.metrics(p[conf], y[conf])
        e = {'all_9_folds': {k: m_all[k] for k in ('log_loss', 'brier', 'accuracy')},
             'confirmation_2024_25': {k: m_conf[k] for k in ('log_loss', 'brier', 'accuracy')},
             'draw_rule': delta_rule(p, y, fold)}
        if name != 'B':
            e['vs_B_all_9_folds'] = {'cluster_bootstrap': cluster_ci(d, fold), 'fold_t': fold_t_ci(d, fold)}
            e['vs_B_confirmation_match_bootstrap'] = match_ci(d[conf])
        rep['models'][name] = e
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(rep['selected_configs']))
    for name, e in rep['models'].items():
        vs = e.get('vs_B_all_9_folds')
        print(f"{name:36s} LL9 {e['all_9_folds']['log_loss']:.4f} conf {e['confirmation_2024_25']['log_loss']:.4f}"
              + (f" | vs B {vs['fold_t']['mean']:+.4f} t{[round(x, 4) for x in vs['fold_t']['ci95']]} "
                 f"{vs['fold_t']['folds_below_zero']}/9 | conf {[round(x, 4) for x in e['vs_B_confirmation_match_bootstrap']]}" if vs else '')
              + f" | δ {e['draw_rule']['final_delta']}")

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    report(C.main('all'))
