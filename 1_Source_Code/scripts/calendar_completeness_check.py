"""Completeness audit of the Transfermarkt non-league calendar used by M1 (rest_days, n7, n14, prev_comp).

Read-only. Internal consistency only, no web sources:
  1. per club-season-competition counts vs format; group-stage completeness; group position -> next stage;
     knockout progression (a club whose last tie it did not lose must have later games); legs; every La Liga
     club enters the Copa del Rey
  2. duplicates, alias club ids, empty scores
  3. two fixtures of one club on one day
  4. gaps of 0-1 days between consecutive fixtures (Transfermarkt non-league + Football-Data La Liga dates)
  5. per-season shares of rest_days <= 3 / non-league prev_comp in context_v2 (break = a season missing data)
Test-set labels are never read: La Liga games of Transfermarkt season 2025 are used for ids and dates only, and
context_v2 holds no outcomes. Cup/European scores are read (group tables), they are not La Liga labels.
Output: data/results/calendar_completeness_2026-11-03.json and calendar_club_season_counts_2026-11-03.csv
"""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import date, timedelta
import csv, json
import availability_feasibility as af

ROOT = Path(__file__).resolve().parents[1]
CTX = ROOT / 'data' / 'processed' / 'context_v2.csv'
OUT_JSON = ROOT / 'data' / 'results' / 'calendar_completeness_2026-11-03.json'
OUT_CSV = ROOT / 'data' / 'results' / 'calendar_club_season_counts_2026-11-03.csv'
SEASONS = [str(y) for y in range(2012, 2026)]                     # Transfermarkt season = start year
COMPS = ['CLQ', 'CL', 'ELQ', 'EL', 'ECLQ', 'UCOL', 'CDR', 'SUC', 'USC', 'KLUB']
PATH = {'CLQ': 'CL', 'CL': 'CL', 'ELQ': 'EL', 'EL': 'EL', 'ECLQ': 'UCOL', 'UCOL': 'UCOL'}   # qualifier + main = one path
UEFA_MAIN = ('CL', 'EL', 'UCOL')
FD_TO_TM = {f'{y % 100:02d}{(y + 1) % 100:02d}': str(y) for y in range(2012, 2027)}

def expected_total(comp, season):
    """Games per competition-season under the format (all clubs); None = not checked."""
    y = int(season)
    if comp == 'CL':
        return 189 if y >= 2024 else 119 if y == 2019 else 125      # 2019/20: single-leg QF/SF in Lisbon
    if comp == 'EL':
        if y >= 2024: return 189
        if y >= 2021: return 141
        return None if y == 2019 else 205                            # 2019/20 single-leg R16 partly, final 8
    if comp == 'UCOL':
        return 153 if y >= 2024 else 141 if y >= 2021 else None
    if comp == 'SUC':
        return 2 if y <= 2017 else 1 if y == 2018 else 3
    if comp == 'USC':
        return 1
    return None

def group_games_per_club(comp, season):
    y = int(season)
    if comp == 'CL': return 8 if y >= 2024 else 6
    if comp == 'EL': return 8 if y >= 2024 else 6
    if comp == 'UCOL': return 6
    return None

def is_group(g):
    return g['round'].lower().startswith('group')

ROUND_RANK = [('qualifying', 1), ('first preliminary', 0), ('first round', 2), ('second round', 3), ('third round', 4),
              ('3rd round', 4), ('4th round', 5), ('intermediate', 6), ('round of 32', 6), ('last 16', 7),
              ('round of 16', 7), ('quarter', 8), ('semi', 9), ('5th place', 10), ('third place', 10), ('final', 11)]

def round_rank(comp, rnd):
    r = rnd.lower()
    for k, v in ROUND_RANK:
        if r.startswith(k):
            return v + (100 if comp in UEFA_MAIN else 0)              # main stage after its qualifiers
    return None

def load():
    tm = list(af.gz_rows(af.R2 / 'tm_games.csv.gz'))
    ctx = list(csv.DictReader(open(CTX, encoding='utf-8')))
    es1 = {g['game_id']: g for g in tm if g['competition_id'] == 'ES1'}
    ids = defaultdict(set)                                           # FD name -> Transfermarkt club id(s)
    for r in ctx:
        g = es1.get(r['tm_game_id'])
        if g:
            ids[r['home']].add(g['home_club_id']); ids[r['away']].add(g['away_club_id'])
    name_of = {next(iter(v)): k for k, v in ids.items() if len(v) == 1}
    for g in tm:                                                     # ES1 2025 = test season: drop the scores
        if g['competition_id'] == 'ES1' and g['season'] == '2025':
            g['home_club_goals'] = g['away_club_goals'] = None
    laliga = defaultdict(set)                                        # TM season -> FD names in La Liga
    for r in ctx:
        laliga[FD_TO_TM[r['season']]].update((r['home'], r['away']))
    return tm, ctx, ids, name_of, laliga

def check_totals(tm):
    n = Counter((g['competition_id'], g['season']) for g in tm if g['competition_id'] in COMPS)
    out = []
    for comp in COMPS:
        for s in SEASONS:
            e = expected_total(comp, s)
            if e is not None and n[(comp, s)] != e:
                out.append({'comp': comp, 'season': s, 'games': n[(comp, s)], 'expected': e})
    return out, {f'{c}_{s}': n[(c, s)] for c in COMPS for s in SEASONS if n[(c, s)]}

def club_games(tm, name_of):
    by = defaultdict(list)                                           # (season, club name, comp) -> games
    for g in tm:
        if g['competition_id'] not in COMPS or g['season'] not in SEASONS:
            continue
        for side in ('home_club_id', 'away_club_id'):
            if g[side] in name_of:
                by[(g['season'], name_of[g[side]], g['competition_id'])].append(g)
    for v in by.values():
        v.sort(key=lambda g: g['date'])
    return by

def opp(g, cid):
    return g['away_club_id'] if g['home_club_id'] == cid else g['home_club_id']

def group_tables(tm, comp, season):
    groups = defaultdict(list)
    for g in tm:
        if g['competition_id'] == comp and g['season'] == season and is_group(g):
            groups[g['round'] if int(season) < 2024 or comp == 'KLUB' else 'league'].append(g)
    return groups

def table(games):
    pts, gd, gf = Counter(), Counter(), Counter()
    for g in games:
        h, a, hg, ag = g['home_club_id'], g['away_club_id'], int(g['home_club_goals']), int(g['away_club_goals'])
        pts[h] += 3 * (hg > ag) + (hg == ag); pts[a] += 3 * (ag > hg) + (hg == ag)
        gd[h] += hg - ag; gd[a] += ag - hg; gf[h] += hg; gf[a] += ag
    return pts, gd, gf

def standings(games, h2h_first):
    """Approximate UEFA order: points, then head-to-head points/GD among the tied clubs (groups to 2023/24),
    then overall GD and goals (league phase from 2024/25)."""
    pts, gd, gf = table(games)
    def key(c):
        tied = {x for x in pts if pts[x] == pts[c]}
        hp, hd, _ = table([g for g in games if g['home_club_id'] in tied and g['away_club_id'] in tied])
        return (-pts[c], -hp[c], -hd[c], -gd[c], -gf[c]) if h2h_first else (-pts[c], -gd[c], -gf[c])
    order = sorted(pts, key=key)
    return order, pts

def matchday_date(tm, comp, season, wk):
    ds = Counter(g['date'] for g in tm if g['competition_id'] == comp and g['season'] == season and is_group(g)
                 and date.fromisoformat(g['date']).isocalendar()[:2] == wk)
    return ds.most_common(1)[0][0] if ds else None

def check_groups(tm, by, ids, name_of):
    """Spanish club group stages: own game count, completeness of the whole group, position -> next stage."""
    out, missing = [], []
    for (s, team, comp), gs in sorted(by.items()):
        grp = [g for g in gs if is_group(g)]
        need = group_games_per_club(comp, s)
        if not grp or need is None:
            continue
        cid = next(iter(ids[team]))
        tables = group_tables(tm, comp, s)
        key = grp[0]['round'] if int(s) < 2024 else 'league'
        table = tables[key]
        clubs = {g[c] for g in table for c in ('home_club_id', 'away_club_id')}
        full = len(clubs) * need // 2
        order, _ = standings(table, int(s) < 2024)
        pos = order.index(cid) + 1
        rec = {'season': s, 'club': team, 'comp': comp, 'group': key, 'own_games': len(grp), 'expected_own': need,
               'group_games': len(table), 'expected_group': full, 'position': pos}
        # next stage expected from the (approximate: points, GD, GF) position
        y = int(s)
        later = lambda c: [g for g in by.get((s, team, c), []) if not is_group(g) and g['date'] > grp[-1]['date']]
        if y >= 2024:
            exp = 'knockout' if pos <= 24 else 'out'
            got = 'knockout' if later(comp) else 'out'
        elif comp == 'CL':
            exp = 'knockout' if pos <= 2 else 'EL knockout' if pos == 3 else 'out'
            got = 'knockout' if later('CL') else 'EL knockout' if later('EL') else 'out'
        elif comp == 'EL' and y >= 2021:
            exp = 'knockout' if pos <= 2 else 'UCOL knockout' if pos == 3 else 'out'
            got = 'knockout' if later('EL') else 'UCOL knockout' if later('UCOL') else 'out'
        else:
            exp = 'knockout' if pos <= 2 else 'out'
            got = 'knockout' if later(comp) else 'out'
        rec.update(next_expected=exp, next_found=got)
        rec['ok'] = len(grp) == need and exp == got
        if len(grp) < need:                                          # locate the missing matchdays
            wks = sorted({date.fromisoformat(g['date']).isocalendar()[:2] for t in tables.values() for g in t})
            own = {date.fromisoformat(g['date']).isocalendar()[:2] for g in grp}
            gaps = [matchday_date(tm, comp, s, w) for w in wks if w not in own]
            rec['missing_matchday_dates'] = gaps
            for d in gaps:
                missing.append({'club': team, 'season': s, 'comp': comp, 'date': d, 'date_quality': 'matchday date'})
        if len(table) < full:
            rec['group_incomplete'] = True
        out.append(rec)
    return out, missing

def check_knockouts(tm, by, ids, laliga):
    """Per Spanish club and competition path: ties in date order; the last tie must be lost (the opponent plays on)
    or be the final; rounds must be contiguous; a '1st leg' needs its '2nd leg'."""
    comp_games = defaultdict(list)
    for g in tm:
        if g['competition_id'] in COMPS:
            comp_games[(g['competition_id'], g['season'])].append(g)
    last_date = {k: max(g['date'] for g in v) for k, v in comp_games.items()}
    plays_after = {}
    def later_games(comps, s, cid, d):
        return [g for c in comps for g in comp_games[(c, s)] if g['date'] > d and cid in (g['home_club_id'], g['away_club_id'])]
    paths = defaultdict(list)                                        # (season, team, path) -> knockout games
    for (s, team, comp), gs in by.items():
        if comp in ('USC',):
            continue
        for g in gs:
            if not is_group(g):
                paths[(s, team, PATH.get(comp, comp))].append(g)
    issues, ties_checked = [], 0
    for (s, team, path), gs in sorted(paths.items()):
        cid = next(iter(ids[team]))
        gs.sort(key=lambda g: g['date'])
        ties = []
        for g in gs:
            if ties and opp(ties[-1][-1], cid) == opp(g, cid) and g['round'].split(' ')[0] == ties[-1][-1]['round'].split(' ')[0]:
                ties[-1].append(g)
            else:
                ties.append([g])
        comps = [c for c in COMPS if PATH.get(c, c) == path]
        for i, t in enumerate(ties):
            ties_checked += 1
            labels = [g['round'].lower() for g in t]
            if any('1st leg' in l for l in labels) != any('2nd leg' in l for l in labels) or len(t) > 2:
                issues.append({'type': 'legs', 'season': s, 'club': team, 'path': path,
                               'games': [(g['date'], g['competition_id'], g['round'], g['home_club_name'], g['away_club_name']) for g in t]})
        last = ties[-1]
        o = opp(last[-1], cid)
        comp = last[-1]['competition_id']
        is_final = last[-1]['round'].lower().startswith('final') and last[-1]['date'] == last_date[(comp, s)]
        opp_on = later_games(comps, s, o, last[-1]['date'])
        own_on = later_games(comps, s, cid, last[-1]['date'])            # won a qualifier, then the group stage
        if not is_final and not opp_on and not own_on:
            # club lost a qualifier and dropped to the next path: fine if it appears there later
            drop = {'CL': ['EL', 'ELQ'], 'EL': ['UCOL', 'ECLQ'], 'UCOL': []}.get(path, [])
            own_drop = later_games(drop, s, cid, last[-1]['date']) if drop else []
            if not own_drop:
                issues.append({'type': 'last_tie_not_lost', 'season': s, 'club': team, 'path': path,
                               'last': (last[-1]['date'], comp, last[-1]['round'], last[-1]['home_club_name'],
                                        last[-1]['away_club_name'], last[-1]['home_club_goals'], last[-1]['away_club_goals'],
                                        last[-1]['aggregate'])})
        # contiguous rounds: ranks seen in this competition-season, club must not skip one between entry and exit
        ranks_all = sorted({round_rank(g['competition_id'], g['round']) for c in comps for g in comp_games[(c, s)]
                            if not is_group(g)} - {None})
        own = [round_rank(g['competition_id'], g['round']) for g in gs]
        own = sorted(set(r for r in own if r is not None))
        if own:
            span = [r for r in ranks_all if own[0] <= r <= own[-1] and r not in (10,)]
            skipped = [r for r in span if r not in own]
            # a skipped stage between qualifiers and the main knockout is the group stage (not a round rank)
            if skipped and not (path in UEFA_MAIN and all(r < 100 or r == 106 for r in skipped)):
                issues.append({'type': 'skipped_round', 'season': s, 'club': team, 'path': path, 'skipped_ranks': skipped,
                               'own_rounds': [(g['date'], g['competition_id'], g['round']) for g in gs]})
    return issues, ties_checked

def check_cup_entry(by, laliga):
    out = []
    for s in SEASONS:
        for team in sorted(laliga[s]):
            if not by.get((s, team, 'CDR')):
                out.append({'season': s, 'club': team})
    return out

def check_records(tm, ids, name_of):
    """Duplicates, alias ids (same club name, different id) in cups/Europe, empty scores."""
    gid = Counter(g['game_id'] for g in tm)
    pair = Counter((g['date'], frozenset((g['home_club_id'], g['away_club_id']))) for g in tm)
    names = defaultdict(set)
    for g in tm:
        for side in ('home', 'away'):
            names[g[side + '_club_name']].add(g[side + '_club_id'])
    own_names = {g[side + '_club_name'] for g in tm for side in ('home', 'away') if g[side + '_club_id'] in name_of}
    alias = {n: sorted(v) for n, v in names.items() if n in own_names and len(v) > 1}
    spanish = [g for g in tm if g['competition_id'] in COMPS and (g['home_club_id'] in name_of or g['away_club_id'] in name_of)]
    empty = [(g['date'], g['competition_id'], g['home_club_name'], g['away_club_name']) for g in spanish
             if g['home_club_goals'] in ('', None)]
    unknown_opp = Counter(g['competition_id'] for g in spanish if not g['home_club_id'] or not g['away_club_id'])
    return {'duplicate_game_ids': sum(v > 1 for v in gid.values()),
            'duplicate_date_pair': [(d, sorted(p)) for (d, p), v in pair.items() if v > 1],
            'alias_ids_same_name': alias, 'spanish_cup_europe_games': len(spanish),
            'empty_scores_spanish': empty, 'missing_club_id_spanish': dict(unknown_opp)}

def calendars(tm, ctx, name_of):
    """club -> sorted [(date, comp)]: Transfermarkt non-league (as annotate_context) + Football-Data SP1 dates."""
    cal = defaultdict(set)
    for g in tm:
        if g['competition_id'] == 'ES1' or g['home_club_goals'] == '':      # same filter as annotate_context
            continue
        for side in ('home_club_id', 'away_club_id'):
            if g[side] in name_of:
                cal[name_of[g[side]]].add((g['date'], g['competition_id']))
    for r in ctx:
        for t in (r['home'], r['away']):
            cal[t].add((r['date'], 'SP1'))
    return {t: sorted(v) for t, v in cal.items()}

def check_gaps(cal):
    same_day, one_day = [], []
    for t, ev in cal.items():
        for (d0, c0), (d1, c1) in zip(ev, ev[1:]):
            gap = (date.fromisoformat(d1) - date.fromisoformat(d0)).days
            if gap == 0:
                same_day.append((t, d0, c0, c1))
            elif gap == 1:
                one_day.append((t, d0, c0, d1, c1))
    return same_day, one_day

def season_breaks(ctx):
    rows = defaultdict(Counter)
    for r in ctx:
        c = rows[r['season']]
        for p in ('h_', 'a_'):
            if r[p + 'sched_ok'] != '1':
                continue
            c['sides'] += 1
            c['rest_le_3'] += int(r[p + 'rest_days']) <= 3
            c['prev_nonleague'] += r[p + 'prev_comp'] not in ('league', '')
            c['n14_sum'] += int(r[p + 'n14'])
    return {s: {'sides': c['sides'], 'rest_le_3': round(c['rest_le_3'] / c['sides'], 3),
                'prev_nonleague': round(c['prev_nonleague'] / c['sides'], 3),
                'mean_n14': round(c['n14_sum'] / c['sides'], 3)} for s, c in sorted(rows.items()) if c['sides']}

def nonleague_per_season(by, laliga):
    out = {}
    for s in SEASONS:
        tot = sum(len(v) for (ss, t, c), v in by.items() if ss == s and t in laliga[s])
        out[s] = {'clubs': len(laliga[s]), 'nonleague_games': tot}
    return out

def impact(ctx, missing):
    """context_v2 sides whose rest_days / prev_comp / n7 / n14 would change if each missing game were inserted."""
    out = []
    for m in missing:
        d = date.fromisoformat(m['date'])
        aff = []
        for r in ctx:
            for p, side in (('h_', 'home'), ('a_', 'away')):
                if r[side] != m['club'] or r[p + 'sched_ok'] != '1':
                    continue
                rd = date.fromisoformat(r['date'])
                if not (d < rd <= d + timedelta(days=14)):
                    continue
                gap = (rd - d).days
                fields = ['n14'] + (['n7'] if gap <= 7 else []) + (['rest_days', 'prev_comp'] if gap < int(r[p + 'rest_days']) else [])
                aff.append({'date': r['date'], 'season': r['season'], 'split': r['split'], 'side': side,
                            'rest_days_now': int(r[p + 'rest_days']), 'rest_days_true': gap if 'rest_days' in fields else int(r[p + 'rest_days']),
                            'n7_now': int(r[p + 'n7']), 'n14_now': int(r[p + 'n14']), 'fields': fields})
        out.append(dict(m, affected=aff))
    return out

def main():
    tm, ctx, ids, name_of, laliga = load()
    by = club_games(tm, name_of)
    totals_bad, totals = check_totals(tm)
    groups, missing = check_groups(tm, by, ids, name_of)
    ko, ties_checked = check_knockouts(tm, by, ids, laliga)
    for i in ko:
        i["club_in_laliga_that_season"] = i["club"] in laliga[i["season"]]
    cal = calendars(tm, ctx, name_of)
    same_day, one_day = check_gaps(cal)
    with open(OUT_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['season', 'club', 'in_laliga'] + COMPS + ['total'])
        for s in SEASONS:
            for t in sorted({t for (ss, t, c) in by if ss == s} | laliga[s]):
                n = [len(by.get((s, t, c), [])) for c in COMPS]
                w.writerow([s, t, int(t in laliga[s])] + n + [sum(n)])
    res = {'checked_date_local': '2026-11-03', 'club_ids': {k: sorted(v) for k, v in ids.items()},
           'unmapped_fd_teams': sorted({r['home'] for r in ctx} - set(ids)),
           '1a_comp_totals_vs_format': totals_bad, '1a_comp_totals': totals,
           '1b_group_stage': [g for g in groups if not g['ok'] or g.get('group_incomplete')],
           '1b_group_stage_checked': len(groups),
           '1c_knockout_issues': ko, '1c_ties_checked': ties_checked,
           '1d_laliga_club_without_cdr': check_cup_entry(by, laliga),
           '2_records': check_records(tm, ids, name_of),
           '3_same_day': same_day, '4_one_day_gaps': one_day,
           '5_season_profile_context_v2': season_breaks(ctx), '5_nonleague_games_laliga_clubs': nonleague_per_season(by, laliga),
           'missing_games_impact': impact(ctx, missing)}
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    show = {k: v for k, v in res.items() if k not in ('club_ids', '1a_comp_totals')}
    print(json.dumps(show, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
