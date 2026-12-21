"""Walk-forward validation of the simple models, one fold per season 2016/17-2024/25.

Fold for season v: fit on 2013/14 .. v-2, early-stop on v-1, evaluate on v. Scaling statistics come from the
fit seasons of each fold. 2025/26 (test) and 2026/27 (forward) are never loaded. The MLP-vs-LR interval is a
season-cluster bootstrap of the per-seed mean accuracy, matching the numbers in the table.
"""
from pathlib import Path
import json
import numpy as np
import train_simple as ts
from pilot_check import TRAIN_SEASONS, VAL_SEASON

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'results' / 'walk_forward_val_2026-10-26.json'
ORDER = TRAIN_SEASONS + [VAL_SEASON]
FOLDS = ORDER[3:]

def fold_data(rows, v):
    i = ORDER.index(v)
    return ts.make_matrices({'fit': [r for r in rows if r['season'] in ORDER[:i - 1]],
                             'stop': [r for r in rows if r['season'] == ORDER[i - 1]],
                             'val': [r for r in rows if r['season'] == v]})

def main():
    rows = [r for r in ts.read_rows() if r['season'] in ORDER]
    folds, pooled = {}, {k: [] for k in ('y', 'frequency', 'logreg', 'mlp')}
    for v in FOLDS:
        xs, ys = fold_data(rows, v)
        share = np.bincount(np.concatenate([ys['fit'], ys['stop']]), minlength=3) / (len(ys['fit']) + len(ys['stop']))
        n = len(ys['val'])
        res = {'rows': {k: int(len(y)) for k, y in ys.items()},
               'majority': ts.metrics(np.tile(np.eye(3)[share.argmax()], (n, 1)), ys['val']),
               'frequency': ts.metrics(np.tile(share, (n, 1)), ys['val'])}
        res['majority']['log_loss'] = None
        pooled['y'].append(ys['val'])
        pooled['frequency'].append(np.tile(share, (n, 1)))
        for kind in ('logreg', 'mlp'):
            probs = [ts.train(kind, seed, xs, ys)[0] for seed in ts.SEEDS]
            runs = [ts.metrics(p, ys['val']) for p in probs]
            res[kind] = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))]
                         for k in ('accuracy', 'macro_f1', 'log_loss', 'brier')}
            res[kind]['draw_recall'] = float(np.mean([r['recall']['D'] for r in runs]))
            pooled[kind].append(np.stack(probs))          # seeds x matches x classes
        folds[v] = res
        print(v, 'fit', res['rows']['fit'], '| maj', round(res['majority']['accuracy'], 3),
              '| LR', [round(x, 3) for x in res['logreg']['accuracy']], round(res['logreg']['macro_f1'][0], 3),
              '| MLP', [round(x, 3) for x in res['mlp']['accuracy']], round(res['mlp']['macro_f1'][0], 3))

    y = np.concatenate(pooled['y'])
    summary = {'matches': int(len(y)), 'frequency': ts.metrics(np.concatenate(pooled['frequency']), y)}
    correct, fold_id = {}, np.concatenate([np.full(len(f), i) for i, f in enumerate(pooled['y'])])
    for kind in ('logreg', 'mlp'):
        probs = np.concatenate(pooled[kind], axis=1)        # seeds x all matches x classes
        runs = [ts.metrics(p, y) for p in probs]
        summary[kind] = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))]
                         for k in ('accuracy', 'macro_f1', 'log_loss', 'brier')}
        summary[kind]['recall'] = {c: float(np.mean([r['recall'][c] for r in runs])) for c in ts.CLASSES}
        correct[kind] = (probs.argmax(2) == y).mean(0)       # per-match share of seeds that were right
    # Paired season-cluster bootstrap: resample whole validation seasons, compare per-seed mean accuracy.
    rng = np.random.default_rng(0)
    diff = correct['mlp'] - correct['logreg']
    seasons = np.arange(len(FOLDS))
    boot = []
    for _ in range(2000):
        pick = rng.choice(seasons, len(seasons))
        boot.append(np.concatenate([diff[fold_id == s] for s in pick]).mean())
    summary['mlp_minus_logreg_accuracy'] = {'mean': float(diff.mean()), 'bootstrap': 'season clusters, 2000 draws',
                                            'ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    report = {'checked_date_local': '2026-10-26',
              'protocol': 'walk-forward: fit 2013/14..v-2, early stop v-1, evaluate v; argmax decisions; 5 seeds',
              'folds': folds, 'pooled_2016_17_to_2024_25': summary}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('pooled', json.dumps({k: summary[k] for k in ('matches', 'mlp_minus_logreg_accuracy')}))
    for kind in ('logreg', 'mlp'):
        print(kind, {k: [round(x, 4) for x in summary[kind][k]] for k in ('accuracy', 'macro_f1', 'log_loss', 'brier')},
              {c: round(x, 3) for c, x in summary[kind]['recall'].items()})
    print('frequency', {k: round(summary['frequency'][k], 4) for k in ('accuracy', 'macro_f1', 'log_loss', 'brier')})

if __name__ == '__main__':
    main()
