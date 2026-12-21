"""Shared walk-forward machinery: folds, fitting one variant on every fold, and a fingerprinted prediction cache.

Folds (as walk_forward.py): for evaluation season v, fit 2013/14 .. v-2, early-stop on v-1, predict v; 9 folds
2016/17-2024/25, 3,420 out-of-sample matches. 2025/26 and 2026/27 are never loaded.

A variant spec is a dict, e.g. {'kind': 'gated', 'head': 'dc', 'drop': 'absence'}; missing keys take DEFAULTS.
'drop' zeroes input groups ('absence', 'schedule', 'load', 'comp', or several joined by '+'); 'context' picks the
context file ('v2', or 'placebo_next' built by validate_m1.py from the *next* fixture instead of the previous one).
run(spec) returns the out-of-sample predictions of every seed. Results are cached under data/results/oos_cache/ with a
fingerprint of the spec, seeds, folds, the model/feature code and the input data, so any change recomputes.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import torch
import train_simple as ts
import train_m1 as m1
import models
from walk_forward import ORDER, FOLDS

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data' / 'results' / 'oos_cache'
DEFAULTS = {'kind': 'b', 'head': 'softmax', 'drop': None, 'absence': 'raw', 'aux_ce': 0.0,
            'lr': 1e-3, 'dropout': 0.3, 'weight_decay': 1e-4, 'hidden': 32, 'context': 'v2'}
DROP_GROUPS = {'absence': m1.ABSENCE, 'schedule': m1.SCHEDULE, 'load': m1.LOAD, 'comp': m1.COMP}
CONTEXTS = {'v2': m1.CTX, 'placebo_next': ROOT / 'data' / 'processed' / 'context_v2_placebo_next.csv'}
FINGERPRINT_FILES = [ROOT / 'scripts' / f for f in ('oos.py', 'models.py', 'train_m1.py', 'train_simple.py', 'walk_forward.py')] + \
                    [ts.FEATS]

def drop_columns(drop):
    return sorted({i for g in drop.split('+') for i in DROP_GROUPS[g]}) if drop else None

def full_spec(spec):
    return {**DEFAULTS, **spec}

def fingerprint(spec):
    h = hashlib.sha256(json.dumps({'spec': full_spec(spec), 'seeds': ts.SEEDS, 'folds': FOLDS}, sort_keys=True).encode())
    for f in FINGERPRINT_FILES + [CONTEXTS[full_spec(spec)['context']]]:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]

def goals(rows):
    return np.array([[float(r['fthg']), float(r['ftag'])] for r in rows], np.float32)

def close_match(rows):
    """Both teams within 2 points over their last five matches (features store per-match averages)."""
    return np.array([abs(float(r['h_pts5']) - float(r['a_pts5'])) * 5 <= 2 + 1e-9 for r in rows])

def fold_parts(rows, v):
    i = ORDER.index(v)
    return {'fit': [r for r in rows if r['season'] in ORDER[:i - 1]],
            'stop': [r for r in rows if r['season'] == ORDER[i - 1]],
            'val': [r for r in rows if r['season'] == v]}

_DATA = {}
def fold_data(v, absence, context='v2'):
    """(xs, cs, ys, subsets, goals) for fold v; memoised per process."""
    if (v, absence, context) not in _DATA:
        if 'rows' not in _DATA:
            _DATA['rows'] = [r for r in ts.read_rows() if r['season'] in ORDER]
        if ('ctx', context) not in _DATA:
            _DATA[('ctx', context)] = m1.read_context(CONTEXTS[context])
        parts = fold_parts(_DATA['rows'], v)
        xs, cs, ys, subsets = m1.matrices(parts, _DATA[('ctx', context)], absence=absence)
        subsets['val']['close_match'] = close_match(parts['val'])
        _DATA[(v, absence, context)] = (xs, cs, ys, subsets, {k: goals(p) for k, p in parts.items()})
    return _DATA[(v, absence, context)]

def fit_fold(spec, v):
    """Train every seed of one variant on fold v; returns per-seed probabilities, expected goals, rho, epochs."""
    s = full_spec(spec)
    xs, cs, ys, _, gl = fold_data(v, s['absence'], s['context'])
    c = m1.drop(cs, drop_columns(s['drop'])) if s['drop'] else cs
    probs, lams, rhos, epochs = [], [], [], []
    for seed in ts.SEEDS:
        torch.manual_seed(seed)
        model = m1.Model(s['kind'], s['head'], dropout=s['dropout'], hidden=s['hidden'])
        model, n_ep, _ = models.train(model, seed, xs, c, ys, gl if s['head'] != 'softmax' else None,
                                      aux_ce=s['aux_ce'], lr=s['lr'], weight_decay=s['weight_decay'])
        p, lam = models.predict(model, xs['val'], c['val'])
        probs.append(p); lams.append(lam); epochs.append(n_ep)
        rhos.append(model.rho().item() if s['head'] == 'dc' else np.nan)
    return np.stack(probs), (None if lams[0] is None else np.stack(lams)), np.array(rhos), np.array(epochs)

def run(spec, verbose=True):
    """Out-of-sample predictions over all folds (cached). Arrays: probs (seeds, N, 3), lam (seeds, N, 2) or empty,
    rho and epochs (folds, seeds), y, fold, goals (N, 2), subsets {name: (N,) bool}."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f'{fingerprint(spec)}.npz'
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    out = {'probs': [], 'lam': [], 'rho': [], 'epochs': [], 'y': [], 'fold': [], 'goals': [],
           'congestion_S1': [], 'absence_ge_1': [], 'close_match': []}
    for fi, v in enumerate(FOLDS):
        p, lam, rho, ep = fit_fold(spec, v)
        _, _, ys, subsets, gl = fold_data(v, full_spec(spec)['absence'], full_spec(spec)['context'])
        out['probs'].append(p); out['rho'].append(rho); out['epochs'].append(ep)
        if lam is not None:
            out['lam'].append(lam)
        out['y'].append(ys['val']); out['fold'].append(np.full(len(ys['val']), fi)); out['goals'].append(gl['val'])
        for k in ('congestion_S1', 'absence_ge_1', 'close_match'):
            out[k].append(subsets['val'][k])
        if verbose:
            print(' ', json.dumps(spec, sort_keys=True), v, f'log loss {ts.metrics(p.mean(0), ys["val"])["log_loss"]:.4f}', flush=True)
    res = {'probs': np.concatenate(out['probs'], axis=1),
           'lam': np.concatenate(out['lam'], axis=1) if out['lam'] else np.empty(0),
           'rho': np.stack(out['rho']), 'epochs': np.stack(out['epochs'])}
    for k in ('y', 'fold', 'goals', 'congestion_S1', 'absence_ge_1', 'close_match'):
        res[k] = np.concatenate(out[k])
    res['spec'] = np.array(json.dumps(full_spec(spec), sort_keys=True))
    np.savez_compressed(path, **res)
    return res

def ensemble_metrics(probs, y):
    """Metrics of the 5-seed ensemble (the final system) plus the per-seed mean and sd, labelled separately."""
    runs = [ts.metrics(q, y) for q in probs]
    ens = ts.metrics(probs.mean(0), y)
    keys = ('accuracy', 'macro_f1', 'log_loss', 'brier')
    return {'ensemble': {**{k: ens[k] for k in keys}, 'recall': ens['recall'], 'predicted_share': ens['predicted_share']},
            'per_seed_mean_sd': {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))] for k in keys},
            'per_seed_draw_recall': float(np.mean([r['recall']['D'] for r in runs]))}
