"""Phase 5 analysis of the walk-forward out-of-sample predictions (9 folds, 2016/17-2024/25, 3,420 matches).

Never loads 2025/26 or 2026/27. Uses the cached predictions of the tuned main variants (oos.run) and of the
comparators (comparators.py); the only training here is the training-curve re-run (fold 9, all seeds), which is
checked to reproduce the cached predictions exactly.

Contents (preregistration section 3; addendum 2 section 2):
- course-required: majority and frequency baselines (class shares of the fold's fit + stop seasons), accuracy,
  macro F1, per-class recall, confusion matrices, error examples, first versus second half of each season;
- draw rule: argmax and sequential delta (fold v uses the delta chosen on folds 1..v-1, fold 1 uses 0). Pooled
  delta results cover folds 2-9 so that every row uses a delta chosen out of sample;
- exploratory subsets (effects and intervals only, no significance claims): congestion S1 (either side rested
  <= 3 days), S2 (rest difference >= 2 days, both observed, each side's rest capped at 14 days exactly as the M1
  input is, so that unequal summer breaks at a season's first round do not count; the uncapped version is kept as
  congestion_S2_uncapped for comparison), absence >= 1, draws, close-match (last-5 points gap <= 2). The
  availability source has an unclear licence; the absence subset is course analysis only;
- reliability: 10 equal-width bins per class on the pooled predictions (figure) and ECE. Because about three
  quarters of P(D) fall into one equal-width bin, ECE is also given with 10 equal-frequency bins, and the M2
  secondary hypothesis (ECE of P(D), B+M2 and B+M1+M2 versus B, season-block bootstrap) is reported both ways;
- training curves on fold 9 (fit and stop H/D/A log loss per epoch) and the epochs-to-stop over all folds and seeds.
  The best epoch is the one models.train restored: epochs - patience when early stopping ended the run.
Writes data/results/analysis_phase5.json and figures under data/results/figures/.
"""
from pathlib import Path
import json, sys
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import oos, models, train_m1 as m1, train_simple as ts
import comparators as C
from comparators import nll
from comparators_report import sequential_pred, match_ci
from walk_forward import FOLDS, ORDER
from walk_forward_m1 import cluster_ci, fold_t_ci

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'results' / 'analysis_phase5.json'
FIG = ROOT / 'data' / 'results' / 'figures'
MAIN = ['B', 'B+M1', 'B+M2', 'B+M1+M2']
SYSTEM = 'B+M1+M2'
D = ts.CLASSES.index('D')
REST_CAP = 14                                   # days; the cap train_m1.side_vector applies to rest_days
PATIENCE, MAX_EPOCHS = 20, 300                  # defaults of models.train, used by every variant

def val_rows():
    """Evaluation rows in oos.run order, built by the same fold_parts the predictions were made with."""
    rows = [r for r in ts.read_rows() if r['season'] in ORDER]
    return [r for v in FOLDS for r in oos.fold_parts(rows, v)['val']]

def baselines(y, fold):
    freq = np.empty((len(y), 3))
    for fi, v in enumerate(FOLDS):
        ys = oos.fold_data(v, 'raw')[2]
        tr = np.concatenate([ys['fit'], ys['stop']])
        freq[fold == fi] = np.bincount(tr, minlength=3) / len(tr)
    return {'Majority': np.eye(3)[freq.argmax(1)], 'Frequency': freq}

def confusion(pred, y):
    return np.array([[int(((y == t) & (pred == p)).sum()) for p in range(3)] for t in range(3)])

def scores(pred, y):
    m = ts.metrics(np.eye(3)[pred], y)
    return {'n': int(len(y)), 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'], 'recall': m['recall'],
            'predicted_share': m['predicted_share'], 'confusion_true_rows_HDA': confusion(pred, y).tolist()}

def ece(p, hit, bins=10, equal_freq=False):
    """Expected calibration error; equal-width bins on [0, 1], or equal-frequency bins (quantiles of p)."""
    if equal_freq:
        idx = np.empty(len(p), int)
        idx[np.argsort(p, kind='stable')] = np.arange(len(p)) * bins // len(p)
    else:
        idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((idx == b).sum() / len(p) * abs(hit[idx == b].mean() - p[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))

def reliability(p, y, bins=10):
    out = {}
    for c, name in enumerate(ts.CLASSES):
        q, hit = p[:, c], (y == c).astype(float)
        idx = np.minimum((q * bins).astype(int), bins - 1)
        out[name] = {'ece': ece(q, hit, bins), 'ece_equal_freq': ece(q, hit, bins, equal_freq=True),
                     'share_in_fullest_bin': float(np.bincount(idx, minlength=bins).max() / len(q)),
                     'bins': [{'lo': b / bins, 'n': int((idx == b).sum()), 'mean_pred': float(q[idx == b].mean()),
                               'observed': float(hit[idx == b].mean())} for b in range(bins) if (idx == b).any()]}
    return out

def ece_diff_ci(pa, pb, y, fold, n=2000, seed=0, equal_freq=False):
    """ECE(P(D)) of a minus b, season-block bootstrap (whole folds resampled)."""
    hit = (y == D).astype(float)
    rng, folds = np.random.default_rng(seed), np.unique(fold)
    e = lambda p, i: ece(p[i, D], hit[i], equal_freq=equal_freq)
    boot = []
    for _ in range(n):
        idx = np.concatenate([np.flatnonzero(fold == f) for f in rng.choice(folds, len(folds))])
        boot.append(e(pa, idx) - e(pb, idx))
    every = np.arange(len(y))
    return [e(pa, every) - e(pb, every), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

def subset_masks(rows, ctx, y):
    """Boolean masks over `rows` (any set of seasons) for the exploratory subsets and the two halves of each season.
    Definitions as preregistration section 3; also used by final_test.py."""
    c = [ctx[(r['season'], r['date'], r['home'])] for r in rows]
    rest = lambda x, p: min(int(x[p + 'rest_days']), REST_CAP)
    both = np.array([x['h_sched_ok'] == '1' and x['a_sched_ok'] == '1' for x in c])
    s1 = np.array([any(x[p + 'sched_ok'] == '1' and int(x[p + 'rest_days']) <= 3 for p in ('h_', 'a_')) for x in c])
    s2 = np.array([b and abs(rest(x, 'h_') - rest(x, 'a_')) >= 2 for x, b in zip(c, both)])
    s2_raw = np.array([b and abs(int(x['h_rest_days']) - int(x['a_rest_days'])) >= 2 for x, b in zip(c, both)])
    absence = np.array([any(x[p + 'inj_ok'] == '1' and float(x[p + 'inj_w']) + float(x[p + 'susp_w']) >= 1
                            for p in ('h_', 'a_')) for x in c])
    half = np.zeros(len(rows), bool)                                  # first half of each season by date
    for v in sorted({r['season'] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r['season'] == v]
        order = sorted(idx, key=lambda i: rows[i]['date'])           # stable: ties keep file order
        half[order[:len(order) // 2]] = True
    return {'congestion_S1': s1, 'congestion_S2': s2, 'congestion_S2_uncapped': s2_raw, 'absence_ge_1': absence,
            'draws': np.asarray(y) == D, 'close_match': oos.close_match(rows),
            'season_first_half': half, 'season_second_half': ~half}

def best_epoch(n_epochs, stop_curve):
    """Epoch whose weights models.train restored. Early stopping ends a run PATIENCE epochs after the last accepted
    improvement, so that epoch is n_epochs - PATIENCE; a run that reached MAX_EPOCHS or broke off on a non-finite
    loss is replayed with train's own acceptance rule (improvement above 1e-4) on the recorded, rounded curve."""
    if n_epochs < MAX_EPOCHS and np.isfinite(stop_curve).all():
        return n_epochs - PATIENCE
    best, at = np.inf, 0
    for i, v in enumerate(stop_curve, 1):
        if np.isfinite(v) and v < best - 1e-4:
            best, at = v, i
    return at

def training_curves(spec, v):
    """Re-train every seed of `spec` on fold v recording fit and stop H/D/A log loss per epoch."""
    s = oos.full_spec(spec)
    xs, cs, ys, _, gl = oos.fold_data(v, s['absence'], s['context'])
    c = m1.drop(cs, oos.drop_columns(s['drop'])) if s['drop'] else cs
    tx, tc, ty = torch.tensor(xs['fit']), torch.tensor(c['fit']), torch.tensor(ys['fit'])
    out, probs = [], []
    for seed in ts.SEEDS:
        torch.manual_seed(seed)
        model = m1.Model(s['kind'], s['head'], dropout=s['dropout'], hidden=s['hidden'])
        fit_curve, plain_eval = [], model.eval
        def eval_and_record():                     # models.train calls model.eval() once per epoch (and once at the end)
            plain_eval()
            with torch.no_grad():
                fit_curve.append(round(nn.functional.nll_loss(model.class_log_probs(model(tx, tc)), ty).item(), 4))
            return model
        model.eval = eval_and_record
        model, n_ep, stop_curve = models.train(model, seed, xs, c, ys, gl if s['head'] != 'softmax' else None,
                                               aux_ce=s['aux_ce'], lr=s['lr'], weight_decay=s['weight_decay'])
        probs.append(models.predict(model, xs['val'], c['val'])[0])
        out.append({'seed': seed, 'epochs': n_ep, 'best_epoch': int(best_epoch(n_ep, stop_curve)),
                    'fit': fit_curve[:n_ep], 'stop': stop_curve})
    return out, np.stack(probs)

def main():
    tuned = {k: v for k, v in json.loads((ROOT / 'configs' / 'tuned_specs.json').read_text(encoding='utf-8')).items()
             if not k.startswith('_')}
    runs = {k: oos.run(tuned[k], verbose=False) for k in MAIN}
    y, fold = runs['B']['y'], runs['B']['fold']
    rows = val_rows()
    assert len(rows) == len(y) and all(ts.CLASSES.index(r['ftr']) == t for r, t in zip(rows, y))
    sel = json.loads((ROOT / 'data' / 'results' / 'comparators_report.json').read_text(encoding='utf-8'))['selected_configs']
    probs = {k: runs[k]['probs'].mean(0) for k in MAIN}
    probs['Dixon-Coles (frozen)'] = C.load_cached(f"dc_frozen_xi{sel['dc_xi']}").mean(0)     # cache only, never refits
    probs['Elo + logistic regression'] = C.load_cached('elo').mean(0)
    base = baselines(y, fold)
    conf, later = fold == fold.max(), fold > 0
    rep = {'protocol': __doc__.strip(), 'n': int(len(y)), 'system': SYSTEM, 'models': {}}

    # course-required metrics, argmax and sequential delta
    seq = {}
    for name, p in {**base, **probs}.items():
        r = {'all_9_argmax': scores(p.argmax(1), y), 'confirmation_2024_25_argmax': scores(p[conf].argmax(1), y[conf])}
        if name not in base:
            seq[name], per_fold = sequential_pred(p, y, fold)
            r.update({'log_loss_all_9': float(nll(p, y).mean()), 'log_loss_confirmation': float(nll(p, y)[conf].mean()),
                      'sequential_delta_per_fold': per_fold,
                      'folds_2_9_sequential_delta': scores(seq[name][later], y[later]),
                      'confirmation_2024_25_sequential_delta': scores(seq[name][conf], y[conf])})
        rep['models'][name] = r

    # first versus second half of each season, and the exploratory subsets
    sub = subset_masks(rows, m1.read_context(oos.CONTEXTS['v2']), y)
    for k in ('congestion_S1', 'absence_ge_1', 'close_match'):       # same definitions as the masks stored by oos.run
        assert (sub[k] == runs['B'][k].astype(bool)).all(), k
    rep['subsets'] = {}
    for sname, mask in sub.items():
        e = {'n': int(mask.sum()), 'n_confirmation': int((mask & conf).sum()), 'models': {}}
        for name, p in probs.items():
            m = {'log_loss': float(nll(p, y)[mask].mean()), 'argmax': scores(p[mask].argmax(1), y[mask]),
                 'sequential_delta_folds_2_9': scores(seq[name][mask & later], y[mask & later])}
            if name != 'B':
                d = (nll(p, y) - nll(probs['B'], y))[mask]
                m['log_loss_vs_B'] = {'match_bootstrap': match_ci(d), 'season_block': cluster_ci(d, fold[mask]),
                                      'fold_t': fold_t_ci(d, fold[mask])}
            e['models'][name] = m
        rep['subsets'][sname] = e

    # error examples: the system's most confident misses on the confirmation fold (argmax)
    p = probs[SYSTEM]
    wrong = np.flatnonzero(conf & (p.argmax(1) != y))
    rep['error_examples_confirmation'] = [
        {'date': rows[i]['date'], 'home': rows[i]['home'], 'away': rows[i]['away'],
         'score': f"{rows[i]['fthg']}-{rows[i]['ftag']}", 'result': ts.CLASSES[y[i]], 'predicted': ts.CLASSES[p[i].argmax()],
         'p_HDA': [round(float(q), 3) for q in p[i]], 'p_true': round(float(p[i, y[i]]), 3),
         'home_pts5': float(rows[i]['h_pts5']) * 5, 'away_pts5': float(rows[i]['a_pts5']) * 5,
         'dixon_coles_p_HDA': [round(float(q), 3) for q in probs['Dixon-Coles (frozen)'][i]]}
        for i in wrong[np.argsort(p[wrong, y[wrong]])][:10]]

    # reliability
    rep['reliability'] = {name: reliability(q, y) for name, q in {**probs, 'Frequency': base['Frequency']}.items()}
    rep['m2_secondary_ece_pD'] = {f'{k} minus B': {'equal_width': ece_diff_ci(probs[k], probs['B'], y, fold),
                                                   'equal_freq': ece_diff_ci(probs[k], probs['B'], y, fold, equal_freq=True)}
                                  for k in ('B+M2', 'B+M1+M2')}

    # training curves (fold 9) and epochs to stop (all folds, all seeds)
    rep['training'] = {}
    for k in MAIN:
        curves, re = training_curves(tuned[k], FOLDS[-1])
        cached = runs[k]['probs'][:, conf]
        rep['training'][k] = {'fold_2024_25': curves, 'reproduces_cached_predictions': bool(np.allclose(re, cached, atol=1e-6)),
                              'epochs_all_folds_seeds': runs[k]['epochs'].tolist(),
                              # None where the run reached MAX_EPOCHS (no curve is cached to replay)
                              'best_epoch_all_folds_seeds': [[int(e) - PATIENCE if e < MAX_EPOCHS else None for e in f]
                                                             for f in runs[k]['epochs']]}
        print(k, 'curves ok' if rep['training'][k]['reproduces_cached_predictions'] else 'CURVES DO NOT REPRODUCE', flush=True)

    figures(rep, probs, y)
    OUT.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding='utf-8')
    print_summary(rep)

def figures(rep, probs, y):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, c in zip(axes, ts.CLASSES):
        ax.plot([0, 1], [0, 1], color='0.7', lw=1)
        for name in ('B', SYSTEM, 'Dixon-Coles (frozen)'):
            b = [x for x in rep['reliability'][name][c]['bins'] if x['n'] >= 20]
            ax.plot([x['mean_pred'] for x in b], [x['observed'] for x in b], 'o-', ms=3,
                    label=f"{name} (ECE {rep['reliability'][name][c]['ece']:.3f})")
        ax.set_title(f'P({c})'); ax.set_xlabel('predicted'); ax.set_ylabel('observed'); ax.legend(fontsize=7)
    fig.suptitle('Reliability, pooled walk-forward 2016/17-2024/25 (3,420 matches; bins with n >= 20)')
    fig.tight_layout(); fig.savefig(FIG / 'reliability_walk_forward.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for ax, k in zip(axes, MAIN):
        for c in rep['training'][k]['fold_2024_25']:
            ax.plot(range(1, len(c['fit']) + 1), c['fit'], color='C0', alpha=.5, lw=1)
            ax.plot(range(1, len(c['stop']) + 1), c['stop'], color='C1', alpha=.5, lw=1)
            ax.axvline(c['best_epoch'], color='0.6', lw=.6, ls=':')
        ax.set_title(k); ax.set_xlabel('epoch')
    axes[0].set_ylabel('H/D/A log loss'); axes[0].plot([], [], color='C0', label='fit'); axes[0].plot([], [], color='C1', label='stop (2023/24)')
    axes[0].legend(fontsize=8)
    fig.suptitle('Training curves, fold 2024/25 (5 seeds; dotted = best stop epoch)')
    fig.tight_layout(); fig.savefig(FIG / 'training_curves_fold9.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    m = rep['models'][SYSTEM]
    for ax, (key, title) in zip(axes, [('confirmation_2024_25_argmax', 'argmax'),
                                       ('confirmation_2024_25_sequential_delta', 'sequential delta')]):
        cm = np.array(m[key]['confusion_true_rows_HDA'])
        ax.imshow(cm, cmap='Blues')
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
        ax.set_xticks(range(3), ts.CLASSES); ax.set_yticks(range(3), ts.CLASSES)
        ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(f'{SYSTEM}, 2024/25, {title}')
    fig.tight_layout(); fig.savefig(FIG / 'confusion_fold9.png', dpi=150); plt.close(fig)

def print_summary(rep):
    print('\nmodel                        acc9   F1(2-9,seqδ) F1 conf seqδ  D-recall conf seqδ')
    for k, m in rep['models'].items():
        s = m.get('folds_2_9_sequential_delta', m['all_9_argmax']); c = m.get('confirmation_2024_25_sequential_delta', m['confirmation_2024_25_argmax'])
        print(f"{k:28s} {m['all_9_argmax']['accuracy']:.3f}  {s['macro_f1']:.3f}        {c['macro_f1']:.3f}        {c['recall']['D']:.3f}")
    print('\nsubset             n     LL vs B (match bootstrap): B+M1   B+M2   B+M1+M2   DC')
    for s, e in rep['subsets'].items():
        print(f"{s:18s} {e['n']:5d}  " + '  '.join(f"{e['models'][k]['log_loss_vs_B']['match_bootstrap'][0]:+.4f}"
                                                 for k in ('B+M1', 'B+M2', 'B+M1+M2', 'Dixon-Coles (frozen)')))
    print('\nECE P(D) equal-width:', {k: round(v['D']['ece'], 4) for k, v in rep['reliability'].items()})
    print('ECE P(D) equal-freq: ', {k: round(v['D']['ece_equal_freq'], 4) for k, v in rep['reliability'].items()})
    print('share of P(D) in the fullest equal-width bin:', round(rep['reliability']['B']['D']['share_in_fullest_bin'], 3))
    print('M2 secondary:', rep['m2_secondary_ece_pD'])

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
