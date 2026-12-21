"""Smoke test of the basic pipeline: simple baselines, logistic regression and the basic MLP on the 16-d features.

Fits on 2013/14-2022/23, early-stops on 2023/24 and reports only the 2024/25 validation season.
The 2025/26 test season and 2026/27 forward season are never loaded into any model.
"""
from pathlib import Path
import csv, json, math
import numpy as np
import torch
from torch import nn
from pilot_check import TRAIN_SEASONS, EARLY_STOP_SEASON, VAL_SEASON

ROOT = Path(__file__).resolve().parents[1]
FEATS = ROOT / 'data' / 'processed' / 'features_v1.csv'
OUT = ROOT / 'data' / 'results' / 'simple_models_val_2026-10-26.json'
FEATURES = ['h_pts5', 'h_gf5', 'h_ga5', 'h_home_pts5', 'h_home_gf5', 'h_home_ga5',
            'a_pts5', 'a_gf5', 'a_ga5', 'a_away_pts5', 'a_away_gf5', 'a_away_ga5',
            'h_sp2_share5', 'a_sp2_share5', 'h_promoted', 'a_promoted']
CLASSES = ['H', 'D', 'A']
SEEDS = [0, 1, 2, 3, 4]

def read_rows():
    return list(csv.DictReader(open(FEATS, encoding='utf-8')))

def make_matrices(parts, extra=None):
    """parts: {'fit'|'stop'|'val': rows}. extra(row) -> list of additional inputs. Scales with fit-split stats only."""
    assert not any(r['split'] in ('test', 'forward') for p in parts.values() for r in p)
    xs = {k: np.array([[float(r[f]) for f in FEATURES] + (extra(r) if extra else []) for r in v], dtype=np.float32)
          for k, v in parts.items()}
    ys = {k: np.array([CLASSES.index(r['ftr']) for r in v]) for k, v in parts.items()}
    mean, std = xs['fit'].mean(0), xs['fit'].std(0) + 1e-6
    return {k: (v - mean) / std for k, v in xs.items()}, ys

def load():
    rows = read_rows()
    return make_matrices({'fit': [r for r in rows if r['season'] in TRAIN_SEASONS and r['season'] != EARLY_STOP_SEASON],
                          'stop': [r for r in rows if r['season'] == EARLY_STOP_SEASON],
                          'val': [r for r in rows if r['season'] == VAL_SEASON]})

def metrics(probs, y):
    pred = probs.argmax(1)
    f1, recall = [], []
    for c in range(3):
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
        recall.append(r)
    onehot = np.eye(3)[y]
    return {'accuracy': float(np.mean(pred == y)), 'macro_f1': float(np.mean(f1)),
            'log_loss': float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)))),
            'brier': float(np.mean(np.sum((probs - onehot) ** 2, 1))),
            'recall': dict(zip(CLASSES, map(float, recall))),
            'predicted_share': dict(zip(CLASSES, [float(np.mean(pred == c)) for c in range(3)]))}

def make_model(kind, in_dim=len(FEATURES)):
    if kind == 'logreg':
        return nn.Linear(in_dim, 3)
    return nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 3))

def train(kind, seed, xs, ys, max_epochs=300, patience=20, in_dim=len(FEATURES)):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model(kind, in_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    xf, yf = torch.tensor(xs['fit']), torch.tensor(ys['fit'])
    xstop, ystop = torch.tensor(xs['stop']), torch.tensor(ys['stop'])
    best, best_state, wait, curve = math.inf, None, 0, []
    for epoch in range(max_epochs):
        model.train()
        for idx in torch.randperm(len(xf)).split(128):
            opt.zero_grad()
            loss = loss_fn(model(xf[idx]), yf[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            fit_loss = loss_fn(model(xf), yf).item()
            stop_loss = loss_fn(model(xstop), ystop).item()
        curve.append((round(fit_loss, 4), round(stop_loss, 4)))
        if stop_loss < best - 1e-4:
            best, best_state, wait = stop_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(xs['val'])), 1).numpy()
    return probs, len(curve), curve

def main():
    xs, ys = load()
    share = np.bincount(np.concatenate([ys['fit'], ys['stop']]), minlength=3) / (len(ys['fit']) + len(ys['stop']))
    n_val = len(ys['val'])
    results = {'checked_date_local': '2026-10-26',
               'protocol': 'fit 2013/14-2022/23, early stop on 2023/24 log loss, report 2024/25; argmax decisions, no draw threshold',
               'rows': {k: int(len(v)) for k, v in ys.items()},
               'majority': metrics(np.tile(np.eye(3)[share.argmax()], (n_val, 1)), ys['val']),
               'frequency': metrics(np.tile(share, (n_val, 1)), ys['val'])}
    results['majority']['log_loss'] = None
    for kind in ('logreg', 'mlp'):
        runs = []
        for seed in SEEDS:
            probs, epochs, curve = train(kind, seed, xs, ys)
            m = metrics(probs, ys['val'])
            m['epochs'] = epochs
            m['curve_first_last'] = [curve[0], curve[-1]]
            runs.append(m)
        summary = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))]
                   for k in ('accuracy', 'macro_f1', 'log_loss', 'brier')}
        results[kind] = {'mean_std': summary, 'runs': runs}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    for k in ('majority', 'frequency'):
        print(k, {m: results[k][m] for m in ('accuracy', 'macro_f1', 'log_loss', 'brier')})
    for k in ('logreg', 'mlp'):
        print(k, {m: [round(v, 4) for v in s] for m, s in results[k]['mean_std'].items()},
              'recall', {c: round(np.mean([r['recall'][c] for r in results[k]['runs']]), 3) for c in CLASSES},
              'pred_share', {c: round(np.mean([r['predicted_share'][c] for r in results[k]['runs']]), 3) for c in CLASSES},
              'epochs', [r['epochs'] for r in results[k]['runs']])

if __name__ == '__main__':
    main()
