"""Exploratory pilot: does information beyond results add accuracy on top of B + Elo?
Walk-forward folds only (2016/17-2024/25, 3,420 matches); 2025/26 and 2026/27 never reach a model or a metric.
Usage: .venv/Scripts/python tools/new_info_pilot.py . data/results/new_info_pilot.json   (about 15 min on CPU)

New inputs (all known before kickoff, built from strictly earlier dates unless stated):
  S  shots: per-match shots and shots on target, for and against, over each team's last 5 and last 20 matches
     with statistics (football-data SP1 all seasons, SP2 from 2017/18); earlier matches only, never the current one
  X  line-up: from the announced starting XI of the match (published about an hour before kickoff):
     - regulars: share of today's XI among the team's 11 most-started players over its previous 10 games
     - continuity: mean starts of today's XI over the team's previous 10 games / 10
     - quality: summed goals + assists per 90 of today's XI over the previous 365 days (any club, any competition)
"""
import sys, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(ROOT / 'scripts'))
import oos, models, train_simple as ts, pilot_check as pc
from walk_forward import FOLDS, ORDER
torch.set_num_threads(8)
ALLOWED = set(pc.SEASONS[:pc.SEASONS.index(ORDER[-1]) + 1])
rows = [r for r in ts.read_rows() if r['season'] in ORDER]
key = lambda r: (r['season'], r['date'], r['home'])

# ---------------- Elo (frozen settings, existing file)
elo = {}
for _, r in pd.read_csv(ROOT / 'data/processed/context_v2_elo.csv', dtype={'season': str}).iterrows():
    if r['season'] in ALLOWED:
        elo[(r['season'], r['date'], r['home'])] = [r['h_susp_w'] * 100, r['a_susp_w'] * 100]

# ---------------- shots from earlier matches
import csv
hist = defaultdict(list)            # team -> [(date, shots_for, shots_against, sot_for, sot_against)]
for div in ('SP1', 'SP2'):
    for s in sorted(ALLOWED):
        f = ROOT / 'data/raw/football_data_manual' / f'{s}_{div}.csv'
        for r in csv.DictReader(open(f, encoding='utf-8-sig', errors='replace')):
            if not r.get('FTR') or not (r.get('HST') or '').strip():
                continue
            d = pc.parse_date(r['Date']).isoformat()
            hs, as_, hst, ast = (float(r[c]) for c in ('HS', 'AS', 'HST', 'AST'))
            hist[r['HomeTeam']].append((d, hs, as_, hst, ast))
            hist[r['AwayTeam']].append((d, as_, hs, ast, hst))
for t in hist:
    hist[t].sort()
fit_means = None
def shots(team, d):
    out = []
    past = [x for x in hist[team] if x[0] < d]
    for n in (5, 20):
        last = past[-n:]
        out += list(np.mean([x[1:] for x in last], 0)) if last else [np.nan] * 4
    return out

# ---------------- line-ups
L = pd.read_csv(ROOT / 'data/external/2026-10-26_round3/tm_game_lineups.csv.gz', usecols=['date', 'game_id', 'club_id', 'player_id', 'type'])
L = L[L.type == 'starting_lineup']
G = pd.read_csv(ROOT / 'data/external/2026-10-22_round2/tm_games.csv.gz', usecols=['game_id', 'home_club_id', 'away_club_id'])
A = pd.read_csv(ROOT / 'data/external/2026-10-26_round3/tm_appearances.csv.gz', usecols=['date', 'player_id', 'goals', 'assists', 'minutes_played'])
ctx = pd.read_csv(ROOT / 'data/processed/context_v2.csv', usecols=['season', 'date', 'home', 'tm_game_id'], dtype={'season': str})
ctx = ctx[ctx.season.isin(ALLOWED)].merge(G, left_on='tm_game_id', right_on='game_id', how='left')
games_of = {c: g.sort_values('date')[['date', 'game_id']].drop_duplicates().values.tolist() for c, g in L.groupby('club_id')}
xi_of = {k: set(g.player_id) for k, g in L.groupby(['game_id', 'club_id'])}
A = A.sort_values(['player_id', 'date'])
app = {p: (g.date.values, np.cumsum(g.goals.values + g.assists.values), np.cumsum(g.minutes_played.values)) for p, g in A.groupby('player_id')}

def player_ga90(p, d):
    """Goals + assists per 90 over [d - 365 days, d), with 270 shrinkage minutes at zero."""
    if p not in app:
        return 0.0
    dates, ga, mins = app[p]
    lo = str((pd.Timestamp(d) - pd.Timedelta(days=365)).date())
    i, j = np.searchsorted(dates, lo), np.searchsorted(dates, d)
    g_ = ga[j - 1] - (ga[i - 1] if i else 0) if j else 0
    m_ = mins[j - 1] - (mins[i - 1] if i else 0) if j else 0
    return 90 * g_ / (m_ + 270)

def lineup(game_id, club, d):
    xi = xi_of.get((game_id, club))
    if not xi or len(xi) != 11:
        return [np.nan] * 3
    prev = [g for dd, g in games_of.get(club, []) if dd < d][-10:]
    starts = defaultdict(int)
    for g in prev:
        for p in xi_of.get((g, club), ()):
            starts[p] += 1
    regulars = set(sorted(starts, key=starts.get, reverse=True)[:11])
    return [len(xi & regulars) / 11, np.mean([starts[p] for p in xi]) / max(len(prev), 1),
            sum(player_ga90(p, d) for p in xi)]

feat = {}
for _, r in ctx.iterrows():
    k = (r['season'], r['date'], r['home'])
    row = next((x for x in rows if key(x) == k), None) if False else None
    feat[k] = {'X': (lineup(r['game_id'], r['home_club_id'], r['date']) + lineup(r['game_id'], r['away_club_id'], r['date']))
               if pd.notna(r['game_id']) else [np.nan] * 6}
for r in rows:
    feat[key(r)]['S'] = shots(r['home'], r['date']) + shots(r['away'], r['date'])
    feat[key(r)]['E'] = elo[key(r)]
print('features built', flush=True)

# fill missing values with the mean over seasons that are always in the fitting data (2013/14-2015/16)
early = [key(r) for r in rows if r['season'] in ORDER[:3]]
fill = {g: np.nanmean(np.array([feat[k][g] for k in early], float), 0) for g in ('S', 'X')}
miss = {g: int(sum(np.isnan(feat[key(r)][g]).any() for r in rows)) for g in ('S', 'X')}
print('rows with missing values:', miss, flush=True)
def extra(groups):
    def f(r):
        out = []
        for g in groups:
            v = np.array(feat[key(r)][g], float)
            out += list(np.where(np.isnan(v), fill.get(g, 0), v))
        return out
    return f

def walk(groups, head, lr, dropout):
    out = []
    for v in FOLDS:
        parts = oos.fold_parts(rows, v)
        xs, ys = ts.make_matrices(parts, extra(groups))
        cs = {k: np.zeros((len(x), 1), np.float32) for k, x in xs.items()}
        gl = {k: oos.goals(p) for k, p in parts.items()}
        ps = []
        for seed in ts.SEEDS:
            torch.manual_seed(seed)
            m = models.Model('b', xs['fit'].shape[1], 1, [], head=head, dropout=dropout, hidden=32)
            m, _, _ = models.train(m, seed, xs, cs, ys, gl if head != 'softmax' else None, lr=lr)
            ps.append(models.predict(m, xs['val'], cs['val'])[0])
        out.append(np.mean(ps, 0))
    return np.concatenate(out)

res = oos.run({'dropout': 0.2, 'lr': 0.003}, verbose=False)
y, fold = res['y'], res['fold']
P = {}
for groups in (('E',), ('E', 'S'), ('E', 'X'), ('E', 'S', 'X')):
    P['B + ' + '+'.join(groups) + ' (M2 head)'] = walk(groups, 'dc', 1e-3, 0.2)
    print('trained', groups, flush=True)
P['B + E+S+X (softmax)'] = walk(('E', 'S', 'X'), 'softmax', 3e-3, 0.2)
import comparators as C
P['Dixon-Coles (frozen)'] = C.load_cached('dc_frozen_xi0.001').mean(0)
P['Dixon-Coles (rolling)'] = C.load_cached('dc_rolling_xi0.001').mean(0)
P['avg: B+E+S+X (M2) & DC rolling'] = (P['B + E+S+X (M2 head)'] + P['Dixon-Coles (rolling)']) / 2

from scipy import stats
nll = lambda p: -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))
def fold_t(d):
    f = np.array([d[fold == i].mean() for i in range(9)])
    h = stats.t.ppf(0.975, 8) * f.std(ddof=1) / 3
    return [float(f.mean()), float(f.mean() - h), float(f.mean() + h), int((f < 0).sum())]
base = 'B + E (M2 head)'
report = {}
print(f"\n{'model':34s} LL9    acc9   acc 24/25 | vs B+E (M2): LL fold-t, folds better | acc pts")
for k, p in P.items():
    hit = (p.argmax(1) == y).astype(float)
    e = {'log_loss': float(nll(p).mean()), 'accuracy': float(hit.mean()), 'accuracy_2024_25': float(hit[fold == 8].mean())}
    if k != base:
        e['vs_base_log_loss'] = fold_t(nll(p) - nll(P[base]))
        e['vs_base_accuracy'] = fold_t(-(hit - (P[base].argmax(1) == y)))
    report[k] = e
    vs = (f"{e['vs_base_log_loss'][0]:+.4f} [{e['vs_base_log_loss'][1]:+.4f}, {e['vs_base_log_loss'][2]:+.4f}] {e['vs_base_log_loss'][3]}/9 | "
          f"{-e['vs_base_accuracy'][0] * 100:+.2f}") if k != base else ''
    print(f"{k:34s} {e['log_loss']:.4f} {e['accuracy']:.4f} {e['accuracy_2024_25']:.4f}   | {vs}")
np.savez_compressed(OUT.with_suffix('.npz'), **{k: v for k, v in P.items()})
OUT.write_text(json.dumps({'missing_rows': miss, 'models': report}, indent=1), encoding='utf-8')
