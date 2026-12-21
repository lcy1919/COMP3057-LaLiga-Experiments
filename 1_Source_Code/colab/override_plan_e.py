"""Plan E (exploratory): more data for B' - other leagues as extra fitting rows, and line-up market values as inputs.

Base: B'+M2 (16 form features + both teams' pre-match Elo, Dixon-Coles goal head) with its tuned hyperparameters
(configs/tuned_specs_prime.json). Variants add
  V  line-up and squad market values (extra_data.Values; 8 values + 2 missing flags)
  L  the four other leagues (E0, D1, I1, F1) as fitting rows, with a 5-way league indicator; their Elo is computed
     per league with the frozen settings. Fold v fits La Liga 2013/14 .. v-2 plus the other leagues 2013/14 .. v-1
     (their season v-1 ends before La Liga season v starts), early-stops on La Liga v-1 and predicts La Liga v.
  P  position-level line-up features: market value and 14-day minutes of the GK / DEF / MID / ATT starters, and the
     attacking starters' goals + assists per 90 (extra_data.Values.positions)
  M1p  a player-level M1: the gated context encoder of models.Model fed with each side's line-up load (14-day minutes
     by position group, 30-day minutes, days since the previous game, regulars share, coverage mask) instead of the
     club calendar
and B' with a softmax head, with and without L (the softmax network overfits fastest, so it gains most from data).
Inputs are standardised with fit-split statistics and clipped to +-CLIP standard deviations (a near-constant column,
such as the share of valued starters, otherwise yields values of 15+ that can blow up the goal head's expected goals);
missing values take the fit-split mean (flags mark them). A seed whose training diverges is dropped from the ensemble
and counted in the report; the run does not stop.
9 walk-forward folds (2016/17-2024/25, 3,420 La Liga matches), 5 seeds, ensemble. Nothing from 2025/26 or later is
read. Not preregistered. Caches under data/results/plan_e/; writes data/results/plan_e.json.
Usage: plan_e.py
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib, inspect, json, sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data' / 'results' / 'plan_e'
OUT = ROOT / 'data' / 'results' / 'plan_e.json'
LAST = '2425'
CLIP = 5.0
WORKERS = int(__import__('os').environ.get('PLAN_E_WORKERS', __import__('os').cpu_count() or 4))
# name: (head, values V, other leagues L, positions P, player-level M1)
VARIANTS = {"B'+M2": ('dc', False, False, False, False), "B'+M2 +V": ('dc', True, False, False, False),
            "B'+M2 +P": ('dc', False, False, True, False), "B'+M2 +V+P": ('dc', True, False, True, False),
            "B'+M1p+M2": ('dc', False, False, False, True), "B'+M1p+M2 +V+P": ('dc', True, False, True, True),
            "B'+M2 +L": ('dc', False, True, False, False), "B'+M2 +V+P+L": ('dc', True, True, True, False),
            "B' (softmax)": ('softmax', False, False, False, False), "B' (softmax) +L": ('softmax', False, True, False, False)}

def _mods():
    import oos, models, train_simple as ts, extra_data as X, elo, pilot_check as pc
    from walk_forward import FOLDS, ORDER
    return oos, models, ts, X, elo, pc, FOLDS, ORDER

def spec(head):
    t = json.loads((ROOT / 'configs' / 'tuned_specs_prime.json').read_text(encoding='utf-8'))
    s = t["B'+M2"] if head == 'dc' else t["B'"]
    return {'dropout': s['dropout'], 'hidden': s['hidden'], 'lr': s['lr'], 'head': head}

def build():
    """Every row (La Liga 2012/13-2024/25 and the four other leagues) as arrays: form (16), elo (2), league (5),
    values (8, NaN where missing), y, goals, season, league code. La Liga rows come first, in features_v1 order."""
    oos, _, ts, X, elo, pc, _, ORDER = _mods()
    keep = set(pc.SEASONS[:pc.SEASONS.index(LAST) + 1])
    V = X.Values()
    sp1 = [r for r in ts.read_rows() if r['season'] in keep]
    pre = elo.ratings()
    blocks = [('SP1', sp1, pre, V.team_map('SP1', sp1))]
    for code in X.OTHER_LEAGUES:
        rows = X.form_rows(code, LAST)
        ms = X.load_league(code, LAST)
        blocks.append((code, rows, X.elo_ratings(ms), V.team_map(code, rows)))
    out = {k: [] for k in ('form', 'elo', 'league', 'values', 'pos', 'pctx', 'y', 'goals', 'season', 'code', 'date', 'home', 'away')}
    for code, rows, ratings, teams in blocks:
        for r in rows:
            out['form'].append([float(r[f]) for f in ts.FEATURES])
            out['elo'].append(ratings[(r['season'], r['date'], r['home'])])
            out['league'].append([float(code == c) for c in X.LEAGUES])
            m = {'date': r['date'], 'fthg': r['fthg'], 'ftag': r['ftag'], 'home': r['home'], 'away': r['away']}
            out['values'].append(V.match(code, m, teams))
            pos, pctx = V.match_positions(code, m, teams)
            out['pos'].append(pos); out['pctx'].append(pctx)
            out['y'].append(ts.CLASSES.index(r['ftr'])); out['goals'].append([float(r['fthg']), float(r['ftag'])])
            for k in ('season', 'date', 'home', 'away'):
                out[k].append(r[k])
            out['code'].append(code)
    return {k: np.array(v) for k, v in out.items()}

def features_path():
    _, _, ts, X, _, _, _, _ = _mods()
    h = hashlib.sha256(LAST.encode())
    h.update(inspect.getsource(build).encode()); h.update(Path(X.__file__).read_bytes()); h.update(ts.FEATS.read_bytes())
    for f in sorted(X.OTHER.glob('*.csv')) + [X.VALUES, X.LINEUPS, X.GAMES]:
        h.update(f.read_bytes())
    return CACHE / f'features_{h.hexdigest()[:16]}.npz'

def matrices(F, v, use_values, use_leagues, use_pos=False):
    """(xs, cs, ys, goals) for La Liga fold v, standardised on the fit split; see the module docstring. cs is the
    player-level context (2 x 8, continuous values standardised on observed fit rows, unobserved rows 0)."""
    _, _, _, _, _, pc, _, ORDER = _mods()
    i = ORDER.index(v)
    sp1, seas = F['code'] == 'SP1', F['season']
    fit = sp1 & np.isin(seas, ORDER[:i - 1])
    if use_leagues:
        fit |= ~sp1 & np.isin(seas, ORDER[:i])
    idx = {'fit': np.flatnonzero(fit), 'stop': np.flatnonzero(sp1 & (seas == ORDER[i - 1])), 'val': np.flatnonzero(sp1 & (seas == v))}
    cols = [F['form'], F['elo']]
    if use_leagues:
        cols.append(F['league'])
    if use_values:
        vals = F['values'].astype(float)
        cols += [vals, np.isnan(vals[:, [0, 4]]).astype(float)]
    if use_pos:
        cols.append(F['pos'].astype(float))
    X_ = np.hstack(cols).astype(float)
    mu = np.nanmean(X_[idx['fit']], 0)
    X_ = np.where(np.isnan(X_), mu, X_)
    sd = X_[idx['fit']].std(0) + 1e-6
    X_ = np.clip((X_ - mu) / sd, -CLIP, CLIP).astype(np.float32)
    C_ = F['pctx'].astype(float).copy()
    half = C_.shape[1] // 2
    for side in (0, half):
        obs = C_[idx['fit'], side + half - 1] == 1
        for j in range(side, side + half - 1):
            m_, s_ = C_[idx['fit']][obs, j].mean(), C_[idx['fit']][obs, j].std() + 1e-6
            C_[:, j] = np.where(C_[:, side + half - 1] == 1, np.clip((C_[:, j] - m_) / s_, -CLIP, CLIP), 0.0)
    C_ = C_.astype(np.float32)
    return ({k: X_[ix] for k, ix in idx.items()}, {k: C_[ix] for k, ix in idx.items()}, {k: F['y'][ix] for k, ix in idx.items()},
            {k: F['goals'][ix].astype(np.float32) for k, ix in idx.items()})

def fit_job(args):
    name, fi, fpath = args
    _, models, ts, _, _, _, FOLDS, _ = _mods()
    head, use_values, use_leagues, use_pos, m1p = VARIANTS[name]
    s = spec(head)
    F = dict(np.load(fpath, allow_pickle=False))
    xs, pc_, ys, gl = matrices(F, FOLDS[fi], use_values, use_leagues, use_pos)
    half = pc_['fit'].shape[1] // 2
    cs = pc_ if m1p else {k: np.zeros((len(x), 1), np.float32) for k, x in xs.items()}
    probs, epochs = [], []
    for seed in ts.SEEDS:
        torch.manual_seed(seed)
        if m1p:
            m = models.Model('gated', xs['fit'].shape[1], half, [half - 1], head=head, dropout=s['dropout'], hidden=s['hidden'])
        else:
            m = models.Model('b', xs['fit'].shape[1], 1, [], head=head, dropout=s['dropout'], hidden=s['hidden'])
        try:
            m, n_ep, _ = models.train(m, seed, xs, cs, ys, gl if head != 'softmax' else None, lr=s['lr'])
        except models.Diverged:
            epochs.append(-1)                                        # recorded; this seed is left out
            continue
        probs.append(models.predict(m, xs['val'], cs['val'])[0]); epochs.append(n_ep)
    if not probs:
        raise RuntimeError(f'{name}, fold {fi}: every seed diverged')
    mean = np.mean(probs, 0)
    return name, fi, np.stack(probs + [mean] * (len(ts.SEEDS) - len(probs))), epochs     # dropped seeds -> ensemble mean

def _init():
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parent))

def run():
    _, _, _, _, _, _, FOLDS, _ = _mods()
    CACHE.mkdir(parents=True, exist_ok=True)
    fpath = features_path()
    if not fpath.exists():
        print('building features ...', flush=True)
        np.savez_compressed(fpath, **build())
    code_h = hashlib.sha256((inspect.getsource(matrices) + inspect.getsource(fit_job) + inspect.getsource(spec)).encode())
    for f in [ROOT / 'scripts' / 'models.py', ROOT / 'configs' / 'tuned_specs_prime.json']:
        code_h.update(f.read_bytes())
    tag = lambda n: f"{n.replace(' ', '').replace('+', '_').replace('(', '').replace(')', '').replace(chr(39), 'p')}_{fpath.stem[-8:]}_{code_h.hexdigest()[:8]}"
    paths = {n: CACHE / f'{tag(n)}.npz' for n in VARIANTS}
    jobs = [(n, fi, str(fpath)) for n in VARIANTS if not paths[n].exists() for fi in range(len(FOLDS))]
    if jobs:
        parts = {}
        with ProcessPoolExecutor(WORKERS, initializer=_init) as ex:
            for n, fi, p, ep in ex.map(fit_job, jobs):
                parts[(n, fi)] = (p, ep)
                if all((n, f) in parts for f in range(len(FOLDS))):
                    np.savez_compressed(paths[n], probs=np.concatenate([parts[(n, f)][0] for f in range(len(FOLDS))], axis=1),
                                        epochs=np.array([parts[(n, f)][1] for f in range(len(FOLDS))]))
                    print('  done', n, flush=True)
    return {n: dict(np.load(paths[n])) for n in VARIANTS}, dict(np.load(fpath))

def report(res, F):
    oos, _, ts, _, _, _, FOLDS, _ = _mods()
    import comparators as C
    from walk_forward_m1 import fold_t_ci
    ref = oos.run(json.loads((ROOT / 'configs' / 'tuned_specs.json').read_text(encoding='utf-8'))['B'], verbose=False)
    y, fold = ref['y'], ref['fold']
    sp1 = F['code'] == 'SP1'
    assert (F['y'][sp1 & np.isin(F['season'], FOLDS)] == y).all()           # same La Liga rows in the same order
    xi = json.loads((ROOT / 'data/results/comparators_report.json').read_text(encoding='utf-8'))['selected_configs']['dc_xi']
    P = {n: r['probs'].mean(0) for n, r in res.items()}
    try:
        P['Dixon-Coles (rolling)'] = C.load_cached(f'dc_rolling_xi{xi}').mean(0)
    except FileNotFoundError:                                        # e.g. on Colab: use the exported copy
        P['Dixon-Coles (rolling)'] = np.load(CACHE / 'reference.npz')['dc_rolling']
    best = min(VARIANTS, key=lambda n: -np.log(np.clip(P[n][np.arange(len(y)), y], 1e-12, 1)).mean())
    P[f'average of {best} and Dixon-Coles (rolling)'] = (P[best] + P['Dixon-Coles (rolling)']) / 2
    nll = lambda p: -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))
    hit = {n: (p.argmax(1) == y).astype(float) for n, p in P.items()}
    rep = {'protocol': __doc__.strip(), 'n': int(len(y)), 'fit_rows_other_leagues': int((~sp1).sum()),
           'value_coverage_la_liga': float(1 - np.isnan(F['values'][sp1 & np.isin(F['season'], FOLDS), 0]).mean()),
           'models': {}}
    base = "B'+M2"
    print(f"\n{'model':48s} LL9    acc9   acc 24/25 | vs B'+M2: LL fold-t (folds better) | acc pts fold-t")
    for n, p in P.items():
        e = {'log_loss': float(nll(p).mean()), 'accuracy': float(hit[n].mean()), 'accuracy_2024_25': float(hit[n][fold == 8].mean()),
             'log_loss_2024_25': float(nll(p)[fold == 8].mean())}
        if n in res:
            ep = res[n]['epochs']
            e['median_epochs'] = float(np.median(ep[ep > 0])); e['diverged_seeds'] = int((ep < 0).sum())
        if n != base:
            e['vs_base_log_loss'] = fold_t_ci(nll(p) - nll(P[base]), fold)
            e['vs_base_accuracy'] = fold_t_ci(hit[n] - hit[base], fold)
        rep['models'][n] = e
        line = f"{n:48s} {e['log_loss']:.4f} {e['accuracy']:.4f} {e['accuracy_2024_25']:.4f}   | "
        if n != base:
            t, a = e['vs_base_log_loss'], e['vs_base_accuracy']
            line += (f"{t['mean']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] {t['folds_below_zero']}/9 | "
                     f"{a['mean'] * 100:+.2f} [{a['ci95'][0] * 100:+.2f}, {a['ci95'][1] * 100:+.2f}]")
        print(line + (f"  (epochs {e['median_epochs']:.0f}" + (f", {e['diverged_seeds']} diverged" if e['diverged_seeds'] else '') + ')'
                      if 'median_epochs' in e else ''))
    print(f"\nother-league fitting rows available: {rep['fit_rows_other_leagues']}; La Liga value coverage {rep['value_coverage_la_liga']:.3f}")
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')

if __name__ == '__main__':
    _init()
    report(*run())
