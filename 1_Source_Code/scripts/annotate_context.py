"""Pre-match context annotation (schema context_v1) for every La Liga match 2012/13-2026/27.

One row per Football-Data SP1 match, two sides (h_, a_). Every field uses only events dated strictly before the
match; every source has its own coverage mask (1 = value observed, 0 = not observable, value left blank).
  schedule  : all competitive fixtures (Transfermarkt non-league games + Football-Data SP1/SP2 league games)
  league    : Football-Data SP1/SP2 only, always available
  absence   : previous La Liga match only (availability_feasibility.absence_weights); a club's La Liga history is
              split into spells at gaps > SPELL_GAP_DAYS, so a promoted club starts a new spell instead of reading
              lineups or injuries from its last top-flight season years earlier
No outcome of the annotated match is read. Outputs: context_v1.csv, its schema, and an audit with a truncation test.
"""
from pathlib import Path
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date
import csv, json, random
import pilot_check as pc
import availability_feasibility as af
import verify_all as va

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / 'data' / 'processed' / 'context_v2.csv'           # v2 = v1 fields + absence deviations
OUT_SCHEMA = ROOT / 'data' / 'processed' / 'context_v2_schema.json'
OUT_AUDIT = ROOT / 'data' / 'results' / 'context_v2_annotation_audit_2026-10-26.json'
SCHED_PILOT = af.R2 / 'laliga_external_schedule_pilot.csv'
TM_SEASONS = [str(y) for y in range(2012, 2026)]
SPELL_GAP_DAYS = 120          # longest La Liga summer break in the data is under 100 days
DEV_WINDOW, DEV_MIN = 10, 3   # absence baseline: mean over the club's last 10 observed matches, needs at least 3
COMP_GROUP = {'ES1': 'league', 'CL': 'ucl', 'CLQ': 'ucl', 'EL': 'uel_uecl', 'ELQ': 'uel_uecl', 'UCOL': 'uel_uecl',
              'ECLQ': 'uel_uecl', 'CDR': 'cup', 'SUC': 'supercup', 'USC': 'supercup'}
SIDE_FIELDS = ['rest_days', 'n7', 'n14', 'prev_comp', 'sched_ok', 'league_rest_days',
               'susp_w', 'susp_ok', 'inj_w', 'inj_ok', 'susp_dev', 'susp_dev_ok', 'inj_dev', 'inj_dev_ok']

def load_sources():
    league, tier2 = pc.load('SP1'), pc.load('SP2')
    tm_es1 = va.tm_league_games()
    name_map, _ = va.team_name_map(league, tm_es1)
    clubs = set(name_map.values())
    other = defaultdict(list)                                   # club id -> [(date, comp)] non-league fixtures
    tm_end = None
    for g in af.gz_rows(af.R2 / 'tm_games.csv.gz'):
        tm_end = max(tm_end or g['date'], g['date'])
        if g['competition_id'] == 'ES1' or not g['home_club_goals']:
            continue
        for side in ('home_club_id', 'away_club_id'):
            if g[side] in clubs:
                other[g[side]].append((date.fromisoformat(g['date']), COMP_GROUP.get(g['competition_id'], 'other')))
    games = {}                                                  # La Liga games in availability_feasibility's shape
    for gs in tm_es1.values():
        for g in gs:
            if g['season'] in TM_SEASONS:
                games[g['game_id']] = {'season': g['season'], 'round': g['round'].split('.')[0].strip(), 'date': g['date'],
                                       'home': g['home_club_id'], 'away': g['away_club_id'],
                                       'hg': int(g['home_club_goals']), 'ag': int(g['away_club_goals'])}
    status, _, avail_clubs = af.load_availability()
    return {'league': league, 'tier2': tier2, 'name_map': name_map, 'other': other, 'tm_end': date.fromisoformat(tm_end),
            'games': games, 'lineup': af.load_lineups(games), 'cards': af.load_cards(games),
            'status': status, 'avail_clubs': avail_clubs}

def truncate(src, cut):
    """Keep fixtures up to `cut` but drop every result, lineup, card and status record from `cut` on (leakage test)."""
    games = {k: g for k, g in src['games'].items() if date.fromisoformat(g['date']) <= cut}
    before = {k for k, g in games.items() if date.fromisoformat(g['date']) < cut}
    rounds = {(g['season'], c, g['round']) for k, g in games.items() if k in before for c in (g['home'], g['away'])}
    return dict(src, league=[m for m in src['league'] if m['date'] <= cut], tier2=[m for m in src['tier2'] if m['date'] <= cut],
                other={c: [e for e in v if e[0] <= cut] for c, v in src['other'].items()}, games=games,
                lineup={k: v for k, v in src['lineup'].items() if k[0] in before},
                cards={k: v for k, v in src['cards'].items() if k[0] in before},
                status={k: v for k, v in src['status'].items() if k[:3] in rounds})

def spells(club_games):
    """Split each club's La Liga sequence at gaps > SPELL_GAP_DAYS (a stay in Segunda)."""
    out = []
    for club, seq in club_games.items():
        cur = [seq[0]]
        for prev, nxt in zip(seq, seq[1:]):
            if (date.fromisoformat(nxt[0]) - date.fromisoformat(prev[0])).days > SPELL_GAP_DAYS:
                out.append((club, cur)); cur = []
            cur.append(nxt)
        out.append((club, cur))
    return out

def deviation(values):
    """values: per match in spell order, a weight or None. Returns (value - mean of the last DEV_WINDOW observed
    earlier values) or None when the value or enough history is missing. Removes the club's own level (strength)."""
    out, seen = [], []
    for v in values:
        base = seen[-DEV_WINDOW:]
        out.append(round(v - sum(base) / len(base), 4) if v is not None and len(base) >= DEV_MIN else None)
        if v is not None:
            seen.append(v)
    return out

def absence(src):
    """(gid, club) -> (injured_w, susp_w, inj_ok, susp_ok, inj_dev, susp_dev); deviations are None if unobserved."""
    games, lineup, cards = src['games'], src['lineup'], src['cards']
    with_cards = {(g, c) for g, c, _ in cards}
    res = {}
    for club, seq in spells(af.club_sequences(games)):
        w = af.absence_weights(games, {club: seq}, src['status'], lineup, cards)
        for i, (_, gid) in enumerate(seq):
            prev = seq[i - 1][1] if i else None
            window = [g for _, g in seq[max(0, i - af.IMPORTANCE_WINDOW):i] if (g, club) in lineup]
            susp_ok = bool(prev and window and (prev, club) in lineup and (prev, club) in with_cards)
            inj_ok = susp_ok and games[prev]['season'] in af.SEASONS and (games[prev]['season'], club) in src['avail_clubs']
            res[(gid, club)] = [w[(gid, club)][0], w[(gid, club)][1], inj_ok, susp_ok]
        keys = [(gid, club) for _, gid in seq]
        inj_dev = deviation([res[k][0] if res[k][2] else None for k in keys])
        susp_dev = deviation([res[k][1] if res[k][3] else None for k in keys])
        for k, a, b in zip(keys, inj_dev, susp_dev):
            res[k] += [a, b]
    return res

def annotate(src, rows_wanted=None):
    league, name_map = src['league'], src['name_map']
    fd_league = defaultdict(list)                               # FD team name -> league dates (SP1 + SP2)
    for m in league + src['tier2']:
        for t in (m['home'], m['away']):
            fd_league[t].append(m['date'])
    for v in fd_league.values():
        v.sort()
    calendar = {}
    for t, club in name_map.items():
        calendar[t] = sorted(src['other'].get(club, []) + [(d, 'league') for d in fd_league[t]])
    tm_by_pair = {(g['season'], g['home'], g['away']): gid for gid, g in src['games'].items()}
    absn = absence(src)
    out = []
    for m in league:
        if rows_wanted is not None and (m['date'], m['home']) not in rows_wanted:
            continue
        d = m['date']
        season_tm = va.TM_SEASON[m['season']]
        hid, aid = name_map.get(m['home']), name_map.get(m['away'])
        gid = tm_by_pair.get((season_tm, hid, aid))
        row = {'season': m['season'], 'split': pc.SPLIT[m['season']], 'date': d.isoformat(), 'home': m['home'],
               'away': m['away'], 'tm_game_id': gid or '',
               'tm_join': '' if gid is None else 'same_date' if src['games'][gid]['date'] == d.isoformat() else 'date_differs'}
        for p, team, club in (('h_', m['home'], hid), ('a_', m['away'], aid)):
            ld = fd_league[team]
            i = bisect_left(ld, d)
            v = {'league_rest_days': (d - ld[i - 1]).days if i else ''}
            cal = calendar.get(team)
            if cal is not None and d <= src['tm_end']:
                prior = cal[:bisect_left(cal, (d,))]
                v.update(rest_days=(d - prior[-1][0]).days if prior else '', prev_comp=prior[-1][1] if prior else '',
                         n7=sum((d - e[0]).days <= 7 for e in prior[-10:]),
                         n14=sum((d - e[0]).days <= 14 for e in prior[-10:]), sched_ok=int(bool(prior)))
            else:
                v.update(rest_days='', prev_comp='', n7='', n14='', sched_ok=0)
            inj_w, susp_w, inj_ok, susp_ok, inj_dev, susp_dev = absn[(gid, club)] if gid else (0, 0, False, False, None, None)
            v.update(susp_w=susp_w if susp_ok else '', susp_ok=int(susp_ok), inj_w=inj_w if inj_ok else '', inj_ok=int(inj_ok),
                     susp_dev='' if susp_dev is None else susp_dev, susp_dev_ok=int(susp_dev is not None),
                     inj_dev='' if inj_dev is None else inj_dev, inj_dev_ok=int(inj_dev is not None))
            row.update({p + k: v[k] for k in SIDE_FIELDS})
        out.append(row)
    return out

def truncation_test(src, n_dates=20, seed=0):
    """Rows dated d must be identical when every event dated >= d is removed from all sources."""
    dates = sorted({m['date'] for m in src['league'] if m['date'] <= src['tm_end'] and m['season'] >= '1314'})
    picked = random.Random(seed).sample(dates, n_dates)
    full = {(r['date'], r['home']): r for r in annotate(src)}
    checked = changed = 0
    for d in picked:
        for r in annotate(truncate(src, d), {(m['date'], m['home']) for m in src['league'] if m['date'] == d}):
            checked += 1
            changed += r != full[(r['date'], r['home'])]
    return {'cut_dates': len(picked), 'rows_checked': checked, 'rows_changed': changed}

def pilot_consistency(rows):
    """Compare with the 2021/22-2025/26 schedule pilot (Transfermarkt-only calendar)."""
    idx = {(r['season'], r['date'], r['home']): r for r in rows}
    res = Counter()
    examples = []
    for p in csv.DictReader(open(SCHED_PILOT, encoding='utf-8-sig')):
        r = idx[(p['season_code'], p['date'], p['home'])]
        for side, pre in (('home', 'h_'), ('away', 'a_')):
            res['sides'] += 1
            same = (str(r[pre + 'rest_days']) == p[side + '_recorded_calendar_gap_days']
                    and str(r[pre + 'n7']) == p[side + '_recorded_matches_previous_7d']
                    and str(r[pre + 'n14']) == p[side + '_recorded_matches_previous_14d'])
            res['identical'] += same
            if not same:
                # the pilot had no Segunda games, so a promoted club's first match shows the whole summer as the gap
                long_gap = int(p[side + '_recorded_calendar_gap_days'] or 999) > 30
                res['differs_pilot_gap_over_30d' if long_gap else 'differs_other'] += 1
                if not long_gap and len(examples) < 10:
                    examples.append([p['date'], p[side], r[pre + 'rest_days'], p[side + '_recorded_calendar_gap_days']])
    return dict(res), examples

def absence_consistency(rows):
    """Compare with availability_feasibility's absence_features.csv (no spell split there)."""
    old = {r['tm_game_id']: r for r in csv.DictReader(open(af.R3 / 'absence_features.csv', encoding='utf-8'))}
    res = Counter()
    for r in rows:
        o = old.get(r['tm_game_id'])
        if not o:
            continue
        for pre, side in (('h_', 'home'), ('a_', 'away')):
            res['sides'] += 1
            if not r[pre + 'inj_ok']:
                res['masked_now'] += 1
                continue
            same = abs(float(r[pre + 'inj_w']) - float(o[side + '_injured_weight'])) < 1e-9 and \
                abs(float(r[pre + 'susp_w']) - float(o[side + '_suspended_weight'])) < 1e-9
            res['identical' if same else 'differs'] += 1
    return dict(res)

def coverage(rows):
    cov = defaultdict(Counter)
    for r in rows:
        c = cov[r['season']]
        c['rows'] += 1
        for k in ('sched_ok', 'susp_ok', 'inj_ok', 'susp_dev_ok', 'inj_dev_ok'):
            c[k] += r['h_' + k] + r['a_' + k]
        c['league_rest_known'] += (r['h_league_rest_days'] != '') + (r['a_league_rest_days'] != '')
    return {s: {k: (round(v / (2 * c['rows']), 3) if k != 'rows' else v) for k, v in c.items()} for s, c in sorted(cov.items())}

def strength_confound(rows, league):
    """Training seasons only: correlation of each team-season's mean absence input with its final points."""
    pts = Counter()
    for m in league:
        if pc.SPLIT[m['season']] == 'train':
            pts[(m['season'], m['home'])] += {'H': 3, 'D': 1, 'A': 0}[m['ftr']]
            pts[(m['season'], m['away'])] += {'H': 0, 'D': 1, 'A': 3}[m['ftr']]
    out = {}
    for field in ('inj_w', 'inj_dev', 'susp_w', 'susp_dev'):
        vals = defaultdict(list)
        for r in rows:
            for p, side in (('h_', 'home'), ('a_', 'away')):
                if r['split'] == 'train' and r[p + field] != '':
                    vals[(r['season'], r[side])].append(float(r[p + field]))
        keys = sorted(vals)
        x = [sum(vals[k]) / len(vals[k]) for k in keys]
        y = [pts[k] for k in keys]
        mx, my = sum(x) / len(x), sum(y) / len(y)
        cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
        sd = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
        out[field] = {'team_seasons': len(keys), 'corr_with_season_points': round(cov / sd, 3)}
    return out

def subsets(rows, season):
    """Benchmark sizes (no outcomes read): congestion S1 and absence (either side weight >= 1)."""
    rs = [r for r in rows if r['season'] == season]
    s1 = sum(any(r[p + 'sched_ok'] and r[p + 'rest_days'] <= 3 for p in ('h_', 'a_')) for r in rs)
    s2 = sum(r['h_sched_ok'] and r['a_sched_ok'] and abs(r['h_rest_days'] - r['a_rest_days']) >= 2 for r in rs)
    absent = sum(any(r[p + 'inj_ok'] and r[p + 'inj_w'] + r[p + 'susp_w'] >= 1 for p in ('h_', 'a_')) for r in rs)
    return {'season': season, 'rows': len(rs), 'congestion_S1_rest_le_3': s1, 'congestion_S2_rest_gap_ge_2': s2,
            'absence_weight_ge_1': absent}

SCHEMA = {
    'version': 'context_v2', 'built': '2026-10-26', 'key': ['season', 'date', 'home', 'away'],
    'rule': 'every value uses only events dated strictly before the match; *_ok = 1 means observed, 0 means not observable '
            '(value blank, model sees mask 0, never an imputed 0 without the mask)',
    'match_fields': {'season': 'Football-Data season code', 'split': 'pilot_check.SPLIT', 'tm_game_id': 'Transfermarkt game id',
                     'tm_join': 'same_date | date_differs (FD date used) | blank (no Transfermarkt game, 2026/27)'},
    'side_fields (prefix h_ / a_)': {
        'rest_days': 'days since the previous competitive fixture of any competition (raw; cap at 14 when used)',
        'n7': 'competitive fixtures in the previous 7 days', 'n14': 'competitive fixtures in the previous 14 days',
        'prev_comp': 'previous fixture: league | ucl | uel_uecl | cup | supercup | other',
        'sched_ok': 'schedule observed: Transfermarkt calendar covers the date (to its snapshot end) and the club is mapped',
        'league_rest_days': 'days since the previous SP1/SP2 league match (Football-Data, all seasons incl. 2026/27)',
        'susp_w': 'start-share-weighted players sent off (red, or 2+ yellows) in the previous La Liga match',
        'susp_ok': 'previous La Liga match in the same spell has lineup and appearance records',
        'inj_w': 'start-share-weighted players recorded injured in the previous La Liga match',
        'inj_ok': 'susp_ok and the previous match is in a season with availability records (2020/21-2025/26)',
        'inj_dev / susp_dev': f'weight minus the mean of the club last {DEV_WINDOW} observed earlier values in the same spell '
                              '(removes the club own level, which tracks team strength)',
        'inj_dev_ok / susp_dev_ok': f'value observed and at least {DEV_MIN} earlier observed values in the spell'},
    'sources': {'schedule': 'transfermarkt-datasets games (snapshot 2026-09-05, last game 2026-07-06) + Football-Data SP1/SP2',
                'absence': 'withqwerty/availability-data @5c6286c (injuries), transfermarkt lineups/appearances (cards, start share)'},
    'spell_rule': f'a club\'s La Liga sequence restarts after a gap > {SPELL_GAP_DAYS} days (a stay in Segunda)',
    'known_limits': ['calendar completeness of Transfermarkt cups is not independently verified',
                     'date-only rest, not hours', 'injury status is retrospective (only the previous match is read)',
                     '2026/27 has no Transfermarkt or availability data: only league_rest_days is observed']}

def main():
    src = load_sources()
    rows = annotate(src)
    with open(OUT_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    OUT_SCHEMA.write_text(json.dumps(SCHEMA, ensure_ascii=False, indent=2), encoding='utf-8')
    pilot, examples = pilot_consistency(rows)
    audit = {'checked_date_local': '2026-10-26', 'rows': len(rows), 'tm_snapshot_last_game': src['tm_end'].isoformat(),
             'tm_join': dict(Counter(r['tm_join'] or 'none' for r in rows)),
             'coverage_by_season': coverage(rows),
             'prev_comp_counts': dict(Counter(r[p + 'prev_comp'] for r in rows for p in ('h_', 'a_'))),
             'truncation_leakage_test': truncation_test(src),
             'vs_schedule_pilot_2021_2026': pilot, 'vs_schedule_pilot_other_examples': examples,
             'vs_absence_features_csv': absence_consistency(rows),
             'strength_confound_train': strength_confound(rows, src['league']),
             'benchmark_sizes': [subsets(rows, s) for s in (pc.VAL_SEASON, '2526')]}
    OUT_AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
