"""Walk-forward evaluation of M2 (Dixon-Coles goal head) against B, one fold per season 2016/17-2024/25.

Same folds, inputs, fixed hyperparameters and seeds as walk_forward_m1.py; every model early-stops on the H/D/A
log loss of the stop season. Variants: B (softmax), B+M2 (DC head), B+M2 without tau (independent Poisson, the
proposal's fallback), B+M2 with a 0.5 cross-entropy auxiliary term. Draw metrics, P(D) reliability, score
diagnostics and the close-match subset (|form points over the last 5| differ by <= 2) are reported.
2025/26 and 2026/27 are never loaded.
"""
from pathlib import Path
import json
import numpy as np
import torch
import train_simple as ts
import models
import oos
from walk_forward import FOLDS
from walk_forward_m1 import fold_t_ci, NLL, paired_vs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'results' / 'walk_forward_m2_val_2026-10-29.json'
# oos.run variant specs; all on the basic MLP trunk
VARIANTS = {'B': {}, 'B+M2': {'head': 'dc'}, 'B+M2_no_tau': {'head': 'poisson'}, 'B+M2_aux_ce': {'head': 'dc', 'aux_ce': 0.5}}
D = ts.CLASSES.index('D')
PD_BINS = np.array([0.0, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 1.0])

def draw_diagnostics(p, y):
    """p: seed-averaged probabilities. Draw-class log loss, mean P(D) vs draw rate, binned reliability, ECE."""
    pd_, is_d = p[:, D], (y == D)
    bins = []
    for lo, hi in zip(PD_BINS[:-1], PD_BINS[1:]):
        m = (pd_ >= lo) & (pd_ < hi)
        if m.sum():
            bins.append({'range': [float(lo), float(hi)], 'n': int(m.sum()), 'mean_pd': float(pd_[m].mean()),
                         'draw_rate': float(is_d[m].mean())})
    ece = sum(b['n'] * abs(b['mean_pd'] - b['draw_rate']) for b in bins) / len(y)
    return {'draw_class_log_loss': float(-np.log(np.clip(pd_[is_d], 1e-12, 1)).mean()),
            'mean_pd': float(pd_.mean()), 'draw_rate': float(is_d.mean()),
            'pd_quantiles_5_50_95': [float(q) for q in np.percentile(pd_, [5, 50, 95])],
            'pd_ece': float(ece), 'pd_reliability': bins}

def score_diagnostics(r, head):
    """Score log-likelihood per seed with each fit's own rho (fold f, seed k), expected-goal error, learned rho."""
    y, fold, g = r['y'], r['fold'], r['goals']
    hg, ag = np.minimum(g[:, 0], models.MAX_GOALS).astype(int), np.minimum(g[:, 1], models.MAX_GOALS).astype(int)
    nll = []
    for k in range(r['lam'].shape[0]):
        per = np.empty(len(y))
        for f in range(len(FOLDS)):
            m = fold == f
            lam = torch.tensor(r['lam'][k, m])
            rho = torch.tensor(float(r['rho'][f, k])) if head == 'dc' else None
            grid = models.score_matrix(lam[:, 0], lam[:, 1], rho).numpy()
            per[m] = -np.log(np.clip(grid[np.arange(m.sum()), hg[m], ag[m]], 1e-12, 1))
        nll.append(per.mean())
    lam = r['lam'].mean(0)
    out = {'score_nll_mean_over_seeds': float(np.mean(nll)),
           'mae_expected_goals_home_away': [float(np.abs(lam[:, 0] - g[:, 0]).mean()), float(np.abs(lam[:, 1] - g[:, 1]).mean())],
           'mean_expected_goals_home_away': [float(lam[:, 0].mean()), float(lam[:, 1].mean())],
           'actual_goals_home_away': [float(g[:, 0].mean()), float(g[:, 1].mean())]}
    if head == 'dc':
        out['rho_mean_sd_over_fits'] = [float(np.nanmean(r['rho'])), float(np.nanstd(r['rho']))]
    return out

def main():
    res = {n: oos.run(spec) for n, spec in VARIANTS.items()}
    y, fold_id = res['B']['y'], res['B']['fold']
    close = res['B']['close_match']
    summary = {'matches': int(len(y)), 'close_match_n': int(close.sum()), 'draw_n': int((y == D).sum())}
    for n, r in res.items():
        s = oos.ensemble_metrics(r['probs'], y)
        p = r['probs'].mean(0)
        s['draw'] = draw_diagnostics(p, y)
        s['close_match_ensemble'] = {k: ts.metrics(p[close], y[close])[k] for k in ('accuracy', 'log_loss')}
        s['epochs_per_fold'] = r['epochs'].tolist()
        head = oos.full_spec(VARIANTS[n])['head']
        if head != 'softmax':
            s['score'] = score_diagnostics(r, head)
        summary[n] = s
    nll = {n: NLL(r['probs'].mean(0), y) for n, r in res.items()}
    correct = {n: (r['probs'].argmax(2) == y).mean(0) for n, r in res.items()}
    draw_nll = {n: -np.log(np.clip(r['probs'].mean(0)[:, D], 1e-12, 1)) for n, r in res.items()}
    others = [n for n in VARIANTS if n != 'B']
    paired = paired_vs('B', others, nll, correct, fold_id, {'close_match': close})
    for n in others:
        paired[n]['draws_only_log_loss_diff_fold_t'] = fold_t_ci((draw_nll[n] - draw_nll['B'])[y == D], fold_id[y == D])
    per_fold_ll = {n: [float((nll[n] - nll['B'])[fold_id == f].mean()) for f in range(len(FOLDS))] for n in others}
    report = {'checked_date_local': '2026-10-29',
              'protocol': 'walk-forward via oos.run (fit 2013/14..v-2, early stop v-1 on H/D/A log loss, evaluate v); basic MLP '
                          'trunk, lr 1e-3, dropout 0.3, wd 1e-4, 5 seeds; ensemble metrics with per-seed mean/sd; argmax, no draw threshold',
              'variants': {n: oos.full_spec(s) for n, s in VARIANTS.items()},
              'pooled_2016_17_to_2024_25': summary, 'paired_vs_B': paired, 'per_fold_log_loss_diff_vs_B': per_fold_ll}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for n in VARIANTS:
        e = summary[n]['ensemble']
        print(f"{n}: ensemble acc {e['accuracy']:.4f} F1 {e['macro_f1']:.4f} LL {e['log_loss']:.4f} Brier {e['brier']:.4f} "
              f"| per-seed LL {summary[n]['per_seed_mean_sd']['log_loss'][0]:.4f}", summary[n].get('score', ''))

if __name__ == '__main__':
    main()
