"""Fit one variant on an explicit {'fit', 'stop', 'val'} split of rows.

oos.py does the same for the walk-forward folds (and caches it); this module takes the rows directly so that the
final test (final_test.py) and plan C (plan_c.py) use one code path for any evaluation season and any extra form
inputs. final_test.py --dry-run checks that it reproduces the walk-forward cache of oos.py exactly.
"""
import numpy as np
import torch
import oos, models, train_m1 as m1, train_simple as ts

def inputs(parts, ctx, spec, extra=None):
    """(xs, cs, ys, goals) for a full spec (oos.full_spec). Form inputs are the 16 features, plus `extra(row)` values
    when given; context inputs get the spec's drop applied. Every input is scaled with fit-split statistics only."""
    xs, cs, ys, _ = m1.matrices(parts, ctx, absence=spec['absence'])
    if extra is not None:
        xs, ys_again = ts.make_matrices(parts, extra)
        assert all((ys[k] == ys_again[k]).all() for k in ys)
    if spec['drop']:
        cs = m1.drop(cs, oos.drop_columns(spec['drop']))
    return xs, cs, ys, {k: oos.goals(p) for k, p in parts.items()}

def fit_seeds(spec, xs, cs, ys, goals, keep_models=False):
    """Train every seed of a full spec (same loop as oos.fit_fold). Returns per-seed probabilities (seeds, n, 3) for
    'val', the epochs each seed ran and, if asked, the trained models."""
    probs, epochs, kept = [], [], []
    for seed in ts.SEEDS:
        torch.manual_seed(seed)
        model = models.Model(spec['kind'], xs['fit'].shape[1], m1.FIELDS_PER_SIDE, m1.MASK_COLS, head=spec['head'],
                             dropout=spec['dropout'], hidden=spec['hidden'])
        model, n_ep, _ = models.train(model, seed, xs, cs, ys, goals if spec['head'] != 'softmax' else None,
                                      aux_ce=spec['aux_ce'], lr=spec['lr'], weight_decay=spec['weight_decay'])
        probs.append(models.predict(model, xs['val'], cs['val'])[0])
        epochs.append(n_ep)
        if keep_models:
            kept.append(model)
    return np.stack(probs), epochs, kept
