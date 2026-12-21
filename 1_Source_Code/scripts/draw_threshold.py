"""Phase 2: draw decision rule. Predict argmax(log P + delta * [class == D]) with delta chosen on out-of-sample data only.

Out-of-sample probabilities come from the walk-forward folds (2016/17-2024/25, same protocol and seeds as
walk_forward_m1/m2); the final system is the 5-seed ensemble, so delta is tuned on ensemble probabilities.
  sequential: fold v uses delta chosen on folds 1..v-1 (fold 1 uses delta = 0)  -> honest estimate of the rule
  final:      delta chosen on all 9 folds (3,420 out-of-sample predictions)       -> the delta frozen for the test
Grid -0.5..1.0 step 0.1, objective macro F1; each model is tuned by the same procedure (its own delta).
Delta never changes log loss or Brier. 2025/26 and 2026/27 are never loaded.
"""
from pathlib import Path
import json, sys
import numpy as np
import train_simple as ts
import oos
from walk_forward import FOLDS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'results' / 'draw_threshold_2026-10-29.json'
FIG = ROOT / 'data' / 'results' / 'figures'
# oos.run specs (fixed hyperparameters); B+M1 is the schedule-only main configuration. After phase 3 tuning, pass
# the tuned specs here: the cache fingerprint includes the spec, so new predictions are computed, never reused.
VARIANTS = {'B': {}, 'B+M1': {'kind': 'gated', 'drop': 'absence'}, 'B+M2': {'head': 'dc'},
            'B+M1+M2': {'kind': 'gated', 'head': 'dc', 'drop': 'absence'}}
GRID = np.round(np.arange(-0.5, 1.0001, 0.1), 1)
D = ts.CLASSES.index('D')

def decide(p, delta):
    logp = np.log(np.clip(p, 1e-12, 1)).copy()
    logp[:, D] += delta
    return logp.argmax(1)

def macro_f1(pred, y):
    return ts.metrics(np.eye(3)[pred], y)['macro_f1']

def best_delta(p, y):
    scores = [macro_f1(decide(p, d), y) for d in GRID]
    return float(GRID[int(np.argmax(scores))]), scores        # ties -> smallest delta

def summary(pred, y):
    m = ts.metrics(np.eye(3)[pred], y)
    return {'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'], 'recall': m['recall'],
            'predicted_share': m['predicted_share']}

def main(tuned=False):
    """tuned=True (command line --tuned): use configs/tuned_specs.json from run_variants.py; this gives the frozen delta."""
    variants, tag = VARIANTS, ''
    if tuned:
        variants = {k: v for k, v in json.loads((ROOT / 'configs' / 'tuned_specs.json').read_text(encoding='utf-8')).items()
                    if not k.startswith('_')}
        tag = '_tuned'
    out = OUT.with_name(OUT.stem.replace('2026-10-29', '2026-11-03') + tag + '.json') if tuned else OUT
    res = {n: oos.run(spec) for n, spec in variants.items()}
    preds, y, fold = {n: r['probs'] for n, r in res.items()}, res['B']['y'], res['B']['fold']
    report = {'checked_date_local': '2026-11-03' if tuned else '2026-10-29', 'grid': GRID.tolist(),
              'protocol': 'ensemble (mean of 5 seeds) walk-forward out-of-sample probabilities from oos.run; sequential '
                          'delta: fold v tuned on folds 1..v-1 (fold 1 delta 0, so folds 2-9 are also reported alone); '
                          'final delta tuned on all 9 folds; objective macro F1',
              'n': int(len(y)), 'variants': {}}
    curves = {}
    for name, p_seeds in preds.items():
        p = p_seeds.mean(0)
        seq_pred, seq_delta = np.empty(len(y), int), []
        for f in range(len(FOLDS)):
            prev, cur = fold < f, fold == f
            d = best_delta(p[prev], y[prev])[0] if prev.any() else 0.0
            seq_delta.append(d)
            seq_pred[cur] = decide(p[cur], d)
        final_d, scores = best_delta(p, y)
        curves[name] = scores
        scored = fold > 0                                   # fold 1 has no earlier folds and keeps delta 0
        report['variants'][name] = {
            'spec': oos.full_spec(variants[name]),
            'log_loss_ensemble': ts.metrics(p, y)['log_loss'],
            'argmax': summary(p.argmax(1), y),
            'sequential_delta': {'per_fold': dict(zip(FOLDS, seq_delta)), 'range': [min(seq_delta), max(seq_delta)],
                                 **summary(seq_pred, y)},
            'folds_2_9_where_delta_is_tuned': {'n': int(scored.sum()), 'argmax': summary(p[scored].argmax(1), y[scored]),
                                               'sequential_delta': summary(seq_pred[scored], y[scored])},
            'confirmation_fold_2024_25': {'argmax': summary(p[fold == len(FOLDS) - 1].argmax(1), y[fold == len(FOLDS) - 1]),
                                          'sequential_delta': summary(seq_pred[fold == len(FOLDS) - 1], y[fold == len(FOLDS) - 1])},
            'final_delta': final_d, 'final_delta_in_sample_macro_f1': max(scores),
            'macro_f1_by_delta': dict(zip(map(str, GRID.tolist()), scores))}
        r = report['variants'][name]
        t9 = r['folds_2_9_where_delta_is_tuned']
        print(f"  folds 2-9: argmax acc {t9['argmax']['accuracy']:.3f} F1 {t9['argmax']['macro_f1']:.3f} | delta acc "
              f"{t9['sequential_delta']['accuracy']:.3f} F1 {t9['sequential_delta']['macro_f1']:.3f} D-rec "
              f"{t9['sequential_delta']['recall']['D']:.3f} D-share {t9['sequential_delta']['predicted_share']['D']:.3f} "
              f"(actual {np.mean(y[scored] == D):.3f})")
        print(f"{name}: argmax acc {r['argmax']['accuracy']:.3f} F1 {r['argmax']['macro_f1']:.3f} D-rec {r['argmax']['recall']['D']:.3f} | "
              f"seq-delta {seq_delta} acc {r['sequential_delta']['accuracy']:.3f} F1 {r['sequential_delta']['macro_f1']:.3f} "
              f"D-rec {r['sequential_delta']['recall']['D']:.3f} D-share {r['sequential_delta']['predicted_share']['D']:.3f} | final delta {final_d}")
    report['tuned_specs'] = tuned
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, scores in curves.items():
        ax.plot(GRID, scores, marker='o', ms=3, label=name)
    ax.axvline(0, color='grey', lw=0.8, ls='--')
    ax.set_xlabel('δ added to log P(D)')
    ax.set_ylabel('macro F1 (3,420 out-of-sample matches)')
    ax.set_title('Draw threshold: macro F1 by δ (walk-forward 2016/17–2024/25' + (', tuned)' if tuned else ')'))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f'draw_threshold_macro_f1{tag}.png', dpi=200)
    print('saved', out.name, 'and figure')

if __name__ == '__main__':
    main(tuned='--tuned' in sys.argv)
