"""Walk-forward comparison of B, B+M1 and its ablations, one fold per season 2016/17-2024/25.

Folds as in walk_forward.py: fit 2013/14 .. v-2, early stop v-1, evaluate v; all scaling from each fold's fit
seasons; fixed hyperparameters; 5 seeds. Paired differences against B: season-cluster bootstrap plus a t interval
over the 9 fold means and the number of folds that improved (9 clusters make the bootstrap alone too narrow).
2025/26 and 2026/27 are never loaded.
"""
from pathlib import Path
import json
import numpy as np
from scipy import stats
import train_simple as ts
import oos
from walk_forward import FOLDS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'results' / 'walk_forward_m1_val_2026-10-26.json'
# Main M1 = schedule only (decided 2026-10-26); absence variants are ablations. Specs are oos.run variant specs.
VARIANTS = {'B': {}, 'B+M1': {'kind': 'gated', 'drop': 'absence'}, 'B+concat': {'kind': 'concat', 'drop': 'absence'},
            'B+M1+absence': {'kind': 'gated'}, 'B+M1+absence_dev': {'kind': 'gated', 'absence': 'dev'},
            'B+M1_absence_only': {'kind': 'gated', 'drop': 'schedule'},
            'B+M1_absence_dev_only': {'kind': 'gated', 'drop': 'schedule', 'absence': 'dev'}}
NLL = lambda p, y: -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))

def cluster_ci(d, fold_id, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    folds = np.unique(fold_id)
    by = [d[fold_id == f] for f in folds]
    boot = [np.concatenate([by[i] for i in rng.choice(len(folds), len(folds))]).mean() for _ in range(n)]
    return [float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

def fold_t_ci(d, fold_id):
    """With only 9 clusters the cluster bootstrap under-covers; also give a t interval over fold means and a count."""
    means = np.array([d[fold_id == f].mean() for f in np.unique(fold_id)])
    half = stats.t.ppf(0.975, len(means) - 1) * means.std(ddof=1) / np.sqrt(len(means))
    return {'mean': float(means.mean()), 'ci95': [float(means.mean() - half), float(means.mean() + half)],
            'folds_below_zero': int((means < 0).sum()), 'folds': len(means)}

def paired_vs(base, others, nll, correct, fold_id, subsets):
    """Paired differences against `base`: season-cluster bootstrap, fold-mean t interval and folds improved."""
    paired = {}
    for n in others:
        d_ll, d_acc = nll[n] - nll[base], correct[n] - correct[base]
        paired[n] = {'all': {'log_loss_diff': cluster_ci(d_ll, fold_id), 'log_loss_diff_fold_t': fold_t_ci(d_ll, fold_id),
                             'accuracy_diff': cluster_ci(d_acc, fold_id), 'accuracy_diff_fold_t': fold_t_ci(d_acc, fold_id)}}
        for s, m in subsets.items():
            paired[n][s] = {'n': int(m.sum()), 'log_loss_diff': cluster_ci(d_ll[m], fold_id[m]),
                            'log_loss_diff_fold_t': fold_t_ci(d_ll[m], fold_id[m]),
                            'accuracy_diff': cluster_ci(d_acc[m], fold_id[m])}
    return paired

def main():
    res = {n: oos.run(spec) for n, spec in VARIANTS.items()}
    y, fold_id = res['B']['y'], res['B']['fold']
    subsets = {s: res['B'][s] for s in ('congestion_S1', 'absence_ge_1')}
    folds = {v: {n: oos.ensemble_metrics(r['probs'][:, fold_id == f], y[fold_id == f])['ensemble'] for n, r in res.items()}
             for f, v in enumerate(FOLDS)}
    summary = {'matches': int(len(y)), 'subset_sizes': {s: int(m.sum()) for s, m in subsets.items()}}
    summary.update({n: oos.ensemble_metrics(r['probs'], y) for n, r in res.items()})
    # paired vs B: per-match log loss of the ensemble, per-match share of seeds correct
    nll = {n: NLL(r['probs'].mean(0), y) for n, r in res.items()}
    correct = {n: (r['probs'].argmax(2) == y).mean(0) for n, r in res.items()}
    paired = paired_vs('B', [n for n in VARIANTS if n != 'B'], nll, correct, fold_id, subsets)
    per_fold_ll = {n: [float((nll[n] - nll['B'])[fold_id == f].mean()) for f in range(len(FOLDS))] for n in paired}
    report = {'checked_date_local': '2026-10-29',
              'protocol': 'walk-forward via oos.run: fit 2013/14..v-2, early stop v-1, evaluate v; fixed hyperparameters; '
                          '5 seeds; metrics of the 5-seed ensemble (final system) with per-seed mean/sd alongside; argmax; '
                          'paired differences vs B with season-cluster bootstrap (2000 draws) and fold-mean t interval',
              'variants': {n: oos.full_spec(s) for n, s in VARIANTS.items()},
              'folds_ensemble': folds, 'pooled_2016_17_to_2024_25': summary, 'paired_vs_B': paired,
              'per_fold_log_loss_diff_vs_B': per_fold_ll}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for n in VARIANTS:
        e, p = summary[n]['ensemble'], summary[n]['per_seed_mean_sd']
        print(f"{n}: ensemble acc {e['accuracy']:.4f} F1 {e['macro_f1']:.4f} LL {e['log_loss']:.4f} | per-seed LL {p['log_loss'][0]:.4f}"
              + ('' if n == 'B' else f" | dLL t {[round(x, 4) for x in paired[n]['all']['log_loss_diff_fold_t']['ci95']]}"))

if __name__ == '__main__':
    main()
