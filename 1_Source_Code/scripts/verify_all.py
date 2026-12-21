"""End-to-end verification: data integrity, cross-source scores, feature recomputation, leakage perturbation
tests, metric implementation and model sanity checks. Uses training/validation seasons only for any model.
"""
from pathlib import Path
import bisect, csv, gzip, io, json, random
from collections import Counter, defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
import pilot_check as pc
import train_simple as ts
import availability_feasibility as af

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'results' / 'verification_2026-10-26.json'
TM_SEASON = {c: str(2000 + int(c[:2])) for c in pc.SEASONS}          # '1213' -> '2012'

# ---------- A. data integrity ----------
def season_structure(matches, n_teams):
    out = {}
    for s in sorted({m['season'] for m in matches}):
        rows = [m for m in matches if m['season'] == s]
        teams = {m['home'] for m in rows} | {m['away'] for m in rows}
        home, away = Counter(m['home'] for m in rows), Counter(m['away'] for m in rows)
        pairs = Counter((m['home'], m['away']) for m in rows)
        same_day = Counter((m['date'], t) for m in rows for t in (m['home'], m['away']))
        bad_ftr = sum(m['ftr'] != ('H' if m['hg'] > m['ag'] else 'A' if m['hg'] < m['ag'] else 'D') for m in rows)
        complete = len(rows) == n_teams * (n_teams - 1)
        out[s] = {'rows': len(rows), 'teams': len(teams), 'complete_double_round_robin': complete and len(teams) == n_teams
                  and all(home[t] == away[t] == n_teams - 1 for t in teams) and max(pairs.values()) == 1,
                  'duplicate_pairs': sum(v > 1 for v in pairs.values()), 'team_twice_same_day': sum(v > 1 for v in same_day.values()),
                  'ftr_mismatch': bad_ftr}
    return out

def final_table(rows):
    pts, gd = Counter(), Counter()
    for m in rows:
        hp = 3 if m['hg'] > m['ag'] else 1 if m['hg'] == m['ag'] else 0
        ap = 3 if m['ag'] > m['hg'] else 1 if m['hg'] == m['ag'] else 0
        pts[m['home']] += hp; pts[m['away']] += ap
        gd[m['home']] += m['hg'] - m['ag']; gd[m['away']] += m['ag'] - m['hg']
    order = sorted(pts, key=lambda t: (-pts[t], -gd[t]))
    return {t: i + 1 for i, t in enumerate(order)}

def promoted_rank_check(league, tier2):
    out = {}
    for i, s in enumerate(pc.SEASONS[1:], 1):
        prev = pc.SEASONS[i - 1]
        prom = {t for m in league if m['season'] == s for t in (m['home'], m['away'])} - \
               {t for m in league if m['season'] == prev for t in (m['home'], m['away'])}
        ranks = final_table([m for m in tier2 if m['season'] == prev])
        out[s] = {t: ranks.get(t) for t in sorted(prom)}
    return out

def tm_league_games():
    tm = defaultdict(list)
    for g in af.gz_rows(af.R2 / 'tm_games.csv.gz'):
        if g['competition_id'] == 'ES1':
            tm[(g['season'], g['date'])].append(g)
    return tm

def team_name_map(league, tm):
    """Football-Data team name -> Transfermarkt club id, by majority vote over games unique on (date, score)."""
    votes = defaultdict(Counter)
    for m in league:
        season = TM_SEASON.get(m['season'])
        if season is None or season > '2025':
            continue
        cands = [g for g in tm[(season, m['date'].isoformat())]
                 if (int(g['home_club_goals']), int(g['away_club_goals'])) == (m['hg'], m['ag'])]
        if len(cands) == 1:
            votes[m['home']][cands[0]['home_club_id']] += 1
            votes[m['away']][cands[0]['away_club_id']] += 1
    return {t: c.most_common(1)[0][0] for t, c in votes.items()}, votes

def cross_source(league):
    """Match every Football-Data La Liga game to Transfermarkt by date and score, learning the team-name map."""
    tm = tm_league_games()
    name_map, votes = team_name_map(league, tm)
    ambiguous = {t: dict(c) for t, c in votes.items() if len(c) > 1}
    by_key = {}
    for (season, date), gs in tm.items():
        for g in gs:
            by_key[(season, g['home_club_id'], g['away_club_id'])] = g
    res = Counter()
    issues = []
    for m in league:
        season = TM_SEASON.get(m['season'])
        if season is None or season > '2025':
            continue
        res['checked'] += 1
        g = by_key.get((season, name_map.get(m['home']), name_map.get(m['away'])))
        if g is None:
            res['no_counterpart'] += 1; issues.append([m['season'], m['date'].isoformat(), m['home'], m['away'], 'missing']); continue
        res['score_equal'] += (int(g['home_club_goals']), int(g['away_club_goals'])) == (m['hg'], m['ag'])
        res['date_equal'] += g['date'] == m['date'].isoformat()
        if g['date'] != m['date'].isoformat() or (int(g['home_club_goals']), int(g['away_club_goals'])) != (m['hg'], m['ag']):
            issues.append([m['season'], m['date'].isoformat(), m['home'], m['away'], g['date'], g['home_club_goals'], g['away_club_goals']])
    return {'counts': dict(res), 'team_names_mapped': len(name_map), 'ambiguous_name_votes': ambiguous, 'issues': issues[:20]}

# ---------- B. independent feature recomputation ----------
def features_independent(league, tier2):
    """Second implementation: per-team date-sorted arrays and bisect, instead of streaming histories."""
    played = defaultdict(list)          # team -> [(date, pts, gf, ga, div, is_home)]
    for m in league + tier2:
        hp = 3 if m['hg'] > m['ag'] else 1 if m['hg'] == m['ag'] else 0
        ap = 3 if m['ag'] > m['hg'] else 1 if m['hg'] == m['ag'] else 0
        played[m['home']].append((m['date'], hp, m['hg'], m['ag'], m['div'], True))
        played[m['away']].append((m['date'], ap, m['ag'], m['hg'], m['div'], False))
    for v in played.values():
        v.sort(key=lambda x: x[0])
    dates = {t: [x[0] for x in v] for t, v in played.items()}
    seasons_teams = defaultdict(set)
    for m in league:
        seasons_teams[m['season']] |= {m['home'], m['away']}
    def avg(rows, k):
        return sum(r[k] for r in rows) / len(rows) if rows else 0.0
    out = {}
    for m in league:
        i = pc.SEASONS.index(m['season'])
        vec = []
        for team, is_home in ((m['home'], True), (m['away'], False)):
            before = played[team][:bisect.bisect_left(dates[team], m['date'])]
            last = before[-5:]
            venue = [r for r in before if r[5] == is_home][-5:]
            vec += [avg(last, 1), avg(last, 2), avg(last, 3), avg(venue, 1), avg(venue, 2), avg(venue, 3)]
            vec.append(sum(r[4] == 'SP2' for r in last) / len(last) if last else 0.0)
            vec.append(float(i > 0 and team not in seasons_teams[pc.SEASONS[i - 1]]))
        # reorder to FEATURES: h6, a6, h_sp2, a_sp2, h_prom, a_prom
        out[(m['date'].isoformat(), m['home'])] = vec[0:6] + vec[8:14] + [vec[6], vec[14], vec[7], vec[15]]
    return out

def perturbation_test(league, tier2, n_dates=20, seed=0):
    rng = random.Random(seed)
    base = features_independent(league, tier2)
    all_dates = sorted({m['date'] for m in league if m['season'] != pc.SEASONS[0]})
    res = Counter()
    for d in rng.sample(all_dates, n_dates):
        changed = [dict(m, hg=rng.randint(0, 6), ag=rng.randint(0, 6)) if m['date'] == d else m for m in league]
        new = features_independent(changed, tier2)
        same_or_before = [k for k in base if k[0] <= d.isoformat()]
        after = [k for k in base if k[0] > d.isoformat()]
        res['keys_on_or_before_checked'] += len(same_or_before)
        res['keys_on_or_before_changed'] += sum(base[k] != new[k] for k in same_or_before)
        res['later_keys_changed'] += sum(base[k] != new[k] for k in after)
    return dict(res)

# ---------- C. absence-feature leakage test ----------
def absence_perturbation(n=150, seed=0):
    games = af.load_games()
    status, _, _ = af.load_availability()
    lineup, cards = af.load_lineups(games), af.load_cards(games)
    club_games = af.club_sequences(games)
    base = af.absence_weights(games, club_games, status, lineup, cards)
    rng = random.Random(seed)
    pairs = [(club, i) for club, seq in club_games.items() for i in range(1, len(seq) - 1)]
    picked, used = [], set()
    for club, i in rng.sample(pairs, len(pairs)):
        if (club, i - 1) in used or (club, i + 1) in used:
            continue
        picked.append((club, i)); used.add((club, i))
        if len(picked) == n:
            break
    s2, c2, l2 = dict(status), dict(cards), dict(lineup)
    for club, i in picked:
        gid = club_games[club][i][1]
        key = (games[gid]['season'], club, games[gid]['round'])
        for k in [k for k in s2 if k[:3] == key]:
            s2[k] = 'injured'                      # pretend everyone was injured in the predicted match
        for k in [k for k in c2 if k[0] == gid and k[1] == club]:
            c2[k] = (2, 1)                         # and everyone was sent off in it
    new = af.absence_weights(games, club_games, s2, l2, c2)
    own = [(club_games[c][i][1], c) for c, i in picked]
    nxt = [(club_games[c][i + 1][1], c) for c, i in picked]
    return {'perturbed_games': len(picked), 'own_feature_changed': sum(base[k] != new[k] for k in own),
            'next_game_feature_changed': sum(base[k] != new[k] for k in nxt)}

# ---------- D/E. metrics and model sanity ----------
def metric_check(seed=0):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet([1, 1, 1], 500).astype(np.float64)
    y = rng.integers(0, 3, 500)
    ours = ts.metrics(p, y)
    brier = float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, 1)))
    ref = {'accuracy': accuracy_score(y, p.argmax(1)), 'macro_f1': f1_score(y, p.argmax(1), average='macro'),
           'log_loss': log_loss(y, p, labels=[0, 1, 2]), 'brier': brier}
    return {k: [round(ours[k], 6), round(float(ref[k]), 6)] for k in ref}

def model_sanity():
    xs, ys = ts.load()
    out = {}
    lr = LogisticRegression(max_iter=2000).fit(xs['fit'], ys['fit'])
    out['sklearn_logreg_val'] = ts.metrics(lr.predict_proba(xs['val']), ys['val'])
    rng = np.random.default_rng(0)
    perm = {k: rng.permutation(v) if k != 'val' else v for k, v in ys.items()}
    runs = [ts.metrics(ts.train('mlp', s, xs, perm)[0], ys['val']) for s in (0, 1, 2)]
    out['mlp_on_shuffled_labels_val'] = {k: float(np.mean([r[k] for r in runs])) for k in ('accuracy', 'macro_f1', 'log_loss')}
    oracle = {k: np.hstack([v, np.eye(3, dtype=np.float32)[ys[k]] + rng.normal(0, 0.3, (len(v), 3)).astype(np.float32)])
              for k, v in xs.items()}
    probs = ts.train('mlp', 0, oracle, ys, in_dim=oracle['fit'].shape[1])[0]
    out['mlp_with_noisy_label_feature_val'] = ts.metrics(probs, ys['val'])
    probs = np.mean([ts.train('mlp', s, xs, ys)[0] for s in ts.SEEDS], 0)
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.linspace(1 / 3, 1, 6)
    table, ece = [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf >= lo) & (conf < hi)
        if sel.sum():
            gap = abs(conf[sel].mean() - (pred[sel] == ys['val'][sel]).mean())
            ece += sel.mean() * gap
            table.append([round(lo, 2), round(hi, 2), int(sel.sum()), round(float(conf[sel].mean()), 3),
                          round(float((pred[sel] == ys['val'][sel]).mean()), 3)])
    out['mlp_val_calibration'] = {'bins[lo,hi,n,mean_conf,accuracy]': table, 'ece': round(float(ece), 4),
                                  'mean_prob_vs_share': {c: [round(float(probs[:, i].mean()), 3),
                                                             round(float(np.mean(ys['val'] == i)), 3)]
                                                         for i, c in enumerate(ts.CLASSES)}}
    return out

def main():
    league, tier2 = pc.load('SP1'), pc.load('SP2')
    report = {'checked_date_local': '2026-10-26'}
    report['sp1_structure'] = season_structure(league, 20)
    report['sp2_structure'] = season_structure(tier2, 22)
    report['promoted_team_rank_in_previous_segunda'] = promoted_rank_check(league, tier2)
    report['football_data_vs_transfermarkt'] = cross_source(league)
    ind = features_independent(league, tier2)
    rows = list(csv.DictReader(open(ts.FEATS, encoding='utf-8')))
    diffs = [max(abs(float(r[f]) - v) for f, v in zip(ts.FEATURES, ind[(r['date'], r['home'])])) for r in rows]
    report['feature_recompute'] = {'rows': len(rows), 'max_abs_diff': max(diffs), 'rows_differing': sum(d > 1e-9 for d in diffs)}
    report['feature_leakage_perturbation'] = perturbation_test(league, tier2)
    report['absence_leakage_perturbation'] = absence_perturbation()
    report['metric_vs_sklearn'] = metric_check()
    report['model_sanity'] = model_sanity()
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=1, default=str))

if __name__ == '__main__':
    main()
