"""Phase 4 comparators, as fixed in advance by configs/preregistration_addendum2_2026-11-03.md section 4.

Same 9 walk-forward folds as the neural variants (fit 2013/14 .. v-2, stop/select on v-1, predict v; 2016/17-2024/25,
3,420 matches), same 16 form features scaled on the fit split. Configurations are chosen on folds 1-8 only; fold 9
(2024/25) is confirmation. 2025/26 and 2026/27 are never loaded into any model.
  xgb16 / xgb_sched  XGBoost on 16-d / 16-d + the M1 schedule inputs (no absence); 8 configs; early stop on v-1; 5 seeds
  tabpfn             TabPFN v2 (tabpfn 9.2.0, local checkpoint, offline), defaults; fit on 2013/14 .. v-1; 5 seeds
  dc_frozen          classic Dixon-Coles, SP1+SP2 joint fit, time decay xi chosen on folds 1-8; refit once at season start
  dc_rolling         the same, refit before every match date of the season (exploratory)
  elo                pre-match Elo difference -> multinomial logistic regression fit on the fit split
  elo_encoder        B + Elo through the M1 encoder (elo.run; tuned B+M1 hyperparameters, schedule and load dropped)
Each model's predictions are cached under data/results/comparators/, keyed per model on a fingerprint of what
determines them: the functions of that model (their source), the shared fold/feature code, that model's input files
(features, context, raw results up to 2024/25, TabPFN checkpoint) and library versions. Editing one model, the
report or this docstring therefore never invalidates another model's cache.
The per-fold cores (xgb_predict, tabpfn_predict, dc_predict, elo_lr_predict) are also what final_test.py calls.
Usage: comparators.py xgb|tabpfn|dc|elo|all      (comparators.py prune deletes cache files of outdated fingerprints)
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import hashlib, inspect, json, os, sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data' / 'results' / 'comparators'
TABPFN_CKPT = ROOT / 'data' / 'external' / 'tabpfn_weights' / 'v2' / 'tabpfn-v2-classifier-finetuned-zk73skhh.ckpt'
XGB_GRID = [{'max_depth': d, 'learning_rate': lr, 'min_child_weight': w}
            for d in (3, 6) for lr in (0.03, 0.1) for w in (1, 10)]
XI_GRID = [0.0, 0.001, 0.002, 0.003, 0.005]          # per day
DC_MAX_ITER = 200                                    # L-BFGS cap for one Dixon-Coles fit (typical fits need 25-60)
WORKERS = 8

def _mods():
    import oos, train_m1 as m1, train_simple as ts
    from walk_forward import FOLDS, ORDER
    return oos, m1, ts, FOLDS, ORDER

def raw_files(last_season):
    """The SP1/SP2 result files pilot_check.load reads, for seasons up to `last_season` (inclusive)."""
    import pilot_check as pc
    out = []
    for code in pc.SEASONS[:pc.SEASONS.index(last_season) + 1]:
        for div in ('SP1', 'SP2'):
            p = pc.RAW / f'{code}_{div}.csv'
            out.append(p if p.exists() else pc.RAW_EXTRA / f'{code}_{div}.csv')
    return out

_DIGEST = {}
def _digest(path):
    if path not in _DIGEST:
        _DIGEST[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return _DIGEST[path]

def _kind(name):
    return next(k for k in ('xgb', 'tabpfn', 'dc', 'elo') if name.startswith(k))

def fingerprint(name):
    """Per-model cache key: only this model's code, inputs and library versions (see the module docstring)."""
    import elo
    oos, m1, ts, FOLDS, ORDER = _mods()
    kind = _kind(name)
    code = {'xgb': (sched_inputs, xgb_predict, _xgb_job), 'tabpfn': (tabpfn_predict, _tabpfn_job),
            'dc': (dc_matches, DC, dc_predict, val_rows, _dc_job), 'elo': (elo_lr_predict, run_elo, elo.ratings)}[kind]
    files = {'xgb': [m1.CTX], 'tabpfn': [TABPFN_CKPT], 'dc': raw_files(ORDER[-1]) + [ROOT / 'scripts' / 'models.py'],
             'elo': raw_files(ORDER[-1])}[kind]
    libs = {'xgb': ['xgboost'], 'tabpfn': ['tabpfn', 'torch'], 'dc': ['torch'], 'elo': ['scikit-learn']}[kind]
    h = hashlib.sha256(json.dumps({'name': name, 'seeds': ts.SEEDS, 'folds': FOLDS, 'grid': XGB_GRID if kind == 'xgb' else None,
                                   'versions': {l: version(l) for l in libs}}, sort_keys=True).encode())
    for fn in (folds, labels) + code:
        h.update(inspect.getsource(fn).encode())
    for f in oos.FINGERPRINT_FILES + files:                    # shared fold/feature code and features_v1.csv first
        h.update(_digest(f).encode())
    return h.hexdigest()[:16]

def cache_path(name):
    return CACHE / f'{name}_{fingerprint(name)}.npz'

def load_cached(name):
    """Cached probs (seeds, N, 3) of one model; never trains. Use this from reports and analyses."""
    path = cache_path(name)
    if not path.exists():
        raise FileNotFoundError(f'no cached predictions for {name} ({path.name}); run comparators.py {_kind(name)} first')
    return np.load(path)['probs']

def cached(name, compute):
    """probs (seeds, N, 3) over all folds, computed once per fingerprint."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = cache_path(name)
    if path.exists():
        return np.load(path)['probs']
    probs = compute()
    np.savez_compressed(path, probs=probs)
    return probs

def folds():
    oos, *_ , FOLDS, _ = _mods()
    for fi, v in enumerate(FOLDS):
        xs, cs, ys, _, _ = oos.fold_data(v, 'raw', 'v2')
        yield fi, v, xs, cs, ys

def labels():
    ys = [(fi, y['val']) for fi, _, _, _, y in folds()]
    return np.concatenate([y for _, y in ys]), np.concatenate([np.full(len(y), fi) for fi, y in ys])

# ---------------- XGBoost ----------------
def sched_inputs(xs, cs):
    _, m1, *_ = _mods()
    keep = [side + i for side in (0, m1.FIELDS_PER_SIDE) for i in range(m1.FIELDS_PER_SIDE) if i not in m1.ABSENCE]
    return {k: np.hstack([xs[k], cs[k][:, keep]]) for k in xs}

def xgb_predict(X, ys, config):
    """Per-seed probabilities (seeds, n, 3) for X['val']: fit on 'fit', early-stop on 'stop'."""
    import xgboost as xgb
    per_seed = []
    for seed in _mods()[2].SEEDS:
        clf = xgb.XGBClassifier(n_estimators=2000, early_stopping_rounds=50, subsample=0.8, colsample_bytree=0.8,
                                reg_lambda=1.0, objective='multi:softprob', eval_metric='mlogloss', tree_method='hist',
                                random_state=seed, n_jobs=2, **config)
        clf.fit(X['fit'], ys['fit'], eval_set=[(X['stop'], ys['stop'])], verbose=False)
        per_seed.append(clf.predict_proba(X['val']))          # uses the best (early-stopped) iteration
    return np.stack(per_seed)

def _xgb_job(args):
    inputs, ci = args
    return np.concatenate([xgb_predict(sched_inputs(xs, cs) if inputs == 'sched' else xs, ys, XGB_GRID[ci])
                           for _, _, xs, cs, ys in folds()], axis=1)

def run_xgb():
    jobs = [(inp, ci) for inp in ('16', 'sched') for ci in range(len(XGB_GRID))]
    path = {j: cache_path(f'xgb{j[0]}_c{j[1]}') for j in jobs}
    todo = [j for j in jobs if not path[j].exists()]
    print(f'xgb: {len(jobs)} configs, {len(todo)} to train', flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for j, p in zip(todo, ex.map(_xgb_job, todo)):
            np.savez_compressed(path[j], probs=p)
            print('  done', j, flush=True)
    return {f'xgb{inp}_c{ci}': load_cached(f'xgb{inp}_c{ci}') for inp, ci in jobs}

# ---------------- TabPFN ----------------
def tabpfn_predict(xs, ys):
    """Per-seed probabilities (seeds, n, 3) for xs['val']; TabPFN has no early stopping, so it is fit on fit + stop."""
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    # tabpfn refuses CPU runs above 1,000 samples (speed guard only); this lifts that guard and nothing else, the
    # 10,000-sample pretraining limit stays enforced (ignore_pretraining_limits is left at its default)
    os.environ['TABPFN_ALLOW_CPU_LARGE_DATASET'] = '1'
    torch.set_num_threads(4)
    from tabpfn import TabPFNClassifier
    X, y = np.vstack([xs['fit'], xs['stop']]), np.concatenate([ys['fit'], ys['stop']])
    per_seed = []
    for seed in _mods()[2].SEEDS:
        clf = TabPFNClassifier(model_path=str(TABPFN_CKPT), device='cpu', random_state=seed)
        clf.fit(X, y)
        assert list(clf.classes_) == [0, 1, 2]
        per_seed.append(clf.predict_proba(xs['val']))
    return np.stack(per_seed)

def _tabpfn_job(fi):
    for f, _, xs, _, ys in folds():
        if f == fi:
            return tabpfn_predict(xs, ys)

def run_tabpfn():
    def compute():
        n = len(_mods()[3])
        with ProcessPoolExecutor(3) as ex:
            parts = list(ex.map(_tabpfn_job, range(n)))
        return np.concatenate(parts, axis=1)
    return {'tabpfn': cached('tabpfn', compute)}

# ---------------- Dixon-Coles ----------------
def dc_matches():
    """SP1 + SP2 results of the warm-up, training and validation seasons only (never 2025/26 or 2026/27)."""
    import pilot_check as pc
    _, _, _, _, ORDER = _mods()
    seasons = set(ORDER) | {'1213'}
    return [m for m in pc.load('SP1') + pc.load('SP2') if m['season'] in seasons]

class DC:
    """Classic Dixon-Coles: log lambda_h = mu + home + att_h - def_a, log lambda_a = mu + att_a - def_h, tau_rho on low
    scores (rho = 0.2 tanh(r), as in M2); time-weighted likelihood w = exp(-xi * days before the fit cutoff)."""
    def __init__(self, teams):
        self.idx = {t: i for i, t in enumerate(sorted(teams))}
        n = len(self.idx)
        self.p = {k: torch.zeros(s, dtype=torch.float64, requires_grad=True)
                  for k, s in (('att', n), ('dfn', n), ('mu', 1), ('home', 1), ('r', 1))}

    def lam(self, h, a):
        p = self.p
        att = p['att'] - p['att'].mean()
        return (torch.exp(p['mu'] + p['home'] + att[h] - p['dfn'][a]), torch.exp(p['mu'] + att[a] - p['dfn'][h]))

    def fit(self, ms, cutoff, xi):
        import models
        h = torch.tensor([self.idx[m['home']] for m in ms]); a = torch.tensor([self.idx[m['away']] for m in ms])
        g = torch.tensor([[min(m['hg'], models.MAX_GOALS), min(m['ag'], models.MAX_GOALS)] for m in ms])
        w = torch.tensor([np.exp(-xi * (cutoff - m['date']).days) for m in ms], dtype=torch.float64)
        opt = torch.optim.LBFGS(list(self.p.values()), max_iter=DC_MAX_ITER, line_search_fn='strong_wolfe')
        def closure():
            opt.zero_grad()
            lh, la = self.lam(h, a)
            grid = models.score_matrix(lh, la, 0.2 * torch.tanh(self.p['r']))
            ll = torch.log(grid[torch.arange(len(ms)), g[:, 0], g[:, 1]].clamp_min(1e-12))
            loss = -(w * ll).sum() / w.sum() + 1e-4 * (self.p['att'].pow(2).sum() + self.p['dfn'].pow(2).sum())
            loss.backward()
            return loss
        opt.step(closure)
        # L-BFGS stops by itself once the gradient or the step is below tolerance; reaching the iteration cap means
        # it did not converge, and the fit must not be used silently
        self.n_iter = opt.state_dict()['state'][0]['n_iter']
        if self.n_iter >= DC_MAX_ITER:
            raise RuntimeError(f'Dixon-Coles fit hit the {DC_MAX_ITER}-iteration cap without converging (xi={xi}, cutoff={cutoff})')
        return self

    def predict(self, rows):
        """Every team of the predicted season is in the index; one with no earlier SP1/SP2 match has no likelihood
        terms, so the small L2 penalty leaves it at average attack and defence."""
        import models
        h = torch.tensor([self.idx[r['home']] for r in rows]); a = torch.tensor([self.idx[r['away']] for r in rows])
        with torch.no_grad():
            lh, la = self.lam(h, a)
            return models.outcome_probs(models.score_matrix(lh, la, 0.2 * torch.tanh(self.p['r']))).numpy()

def val_rows(v):
    oos, _, ts, _, ORDER = _mods()
    return oos.fold_parts([r for r in ts.read_rows() if r['season'] in ORDER], v)['val']

def dc_predict(ms, rows, xi, rolling):
    """H/D/A probabilities (n, 3) for `rows` (one season) from results `ms`. Frozen: one fit on everything before the
    season's first match. Rolling: refit before every match date on everything before that date."""
    from datetime import date
    start = min(date.fromisoformat(r['date']) for r in rows)
    teams = {t for m in ms for t in (m['home'], m['away'])}
    if not rolling:
        model = DC(teams).fit([m for m in ms if m['date'] < start], start, xi)
        return model.predict(rows)
    out, model = np.empty((len(rows), 3)), DC(teams)
    for d in sorted({r['date'] for r in rows}):
        dd = date.fromisoformat(d)
        model.fit([m for m in ms if m['date'] < dd], dd, xi)            # warm start from the previous date
        sel = [i for i, r in enumerate(rows) if r['date'] == d]
        out[sel] = model.predict([rows[i] for i in sel])
    return out

def _dc_job(args):
    fi, xi, rolling = args
    torch.set_num_threads(2)
    return dc_predict(dc_matches(), val_rows(_mods()[3][fi]), xi, rolling)

def run_dc():
    n = len(_mods()[3])
    res = {}
    for xi in XI_GRID:
        def compute(xi=xi):
            with ProcessPoolExecutor(WORKERS) as ex:
                return np.concatenate(list(ex.map(_dc_job, [(fi, xi, False) for fi in range(n)])))[None]
        res[f'dc_frozen_xi{xi}'] = cached(f'dc_frozen_xi{xi}', compute)
    y, fold = labels()
    best = select({k: p for k, p in res.items()}, y, fold)
    xi = float(best.split('xi')[1])
    def compute_roll():
        with ProcessPoolExecutor(WORKERS) as ex:
            return np.concatenate(list(ex.map(_dc_job, [(fi, xi, True) for fi in range(n)])))[None]
    res[f'dc_rolling_xi{xi}'] = cached(f'dc_rolling_xi{xi}', compute_roll)
    return res

# ---------------- Elo ----------------
def elo_lr_predict(parts, pre):
    """Pre-match Elo difference -> multinomial logistic regression fit on the 'fit' rows; probabilities for 'val'."""
    from sklearn.linear_model import LogisticRegression
    ts = _mods()[2]
    X = {k: np.array([[(lambda e: (e[0] - e[1]) / 100)(pre[(r['season'], r['date'], r['home'])])] for r in p]) for k, p in parts.items()}
    y_fit = np.array([ts.CLASSES.index(r['ftr']) for r in parts['fit']])
    return LogisticRegression(C=1e4, max_iter=1000).fit(X['fit'], y_fit).predict_proba(X['val'])

def elo_encoder_spec():
    """The Elo encoder comparator: tuned B+M1 with Elo in the context slots and the schedule and load inputs dropped."""
    tuned = json.loads((ROOT / 'configs' / 'tuned_specs.json').read_text(encoding='utf-8'))
    return {**{k: v for k, v in tuned['B+M1'].items() if k != 'drop'}, 'context': 'elo', 'drop': 'schedule+load'}

def run_elo():
    import elo
    oos, _, ts, FOLDS, ORDER = _mods()
    def compute():
        pre = elo.ratings()
        rows = [r for r in ts.read_rows() if r['season'] in ORDER]
        return np.concatenate([elo_lr_predict(oos.fold_parts(rows, v), pre) for v in FOLDS])[None]
    return {'elo': cached('elo', compute), 'elo_encoder': elo.run(elo_encoder_spec(), verbose=False)['probs']}

# ---------------- selection (used by run_dc and comparators_report.py) ----------------
def nll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))

def select(cands, y, fold):
    """Name of the candidate with the lowest ensemble log loss on folds 1-8 (selection data)."""
    sel = fold < fold.max()
    return min(cands, key=lambda k: nll(cands[k].mean(0), y)[sel].mean())

def prune():
    """Delete cached predictions whose fingerprint no longer matches the current code and inputs."""
    names = ([f'xgb{i}_c{c}' for i in ('16', 'sched') for c in range(len(XGB_GRID))] + ['tabpfn', 'elo'] +
             [f'dc_{k}_xi{xi}' for k in ('frozen', 'rolling') for xi in XI_GRID])
    current = {cache_path(n) for n in names}
    stale = [p for p in CACHE.glob('*.npz') if p not in current]
    for p in stale:
        p.unlink()
    print(f'comparators cache: kept {len(list(CACHE.glob("*.npz")))}, removed {len(stale)} stale')

def main(what):
    models = {}
    if what in ('xgb', 'all'):
        models.update(run_xgb())
    if what in ('tabpfn', 'all'):
        models.update(run_tabpfn())
    if what in ('dc', 'all'):
        models.update(run_dc())
    if what in ('elo', 'all'):
        models.update(run_elo())
    return models

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if sys.argv[1:] == ['prune']:
        prune()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else 'all')
