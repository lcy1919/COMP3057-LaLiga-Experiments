"""Extra data approved on 2026-11-25: four more leagues (training data) and dated player market values (features).

Leagues: football-data.co.uk E0 (England), D1 (Germany), I1 (Italy), F1 (France), seasons 2012/13-2024/25, in
data/raw/football_data_2026-11-25_other_leagues/ (audit.json there). La Liga stays the only league that is predicted
or evaluated; the other leagues only add fitting rows. No second-tier results exist for them, so their promoted
teams start with an empty record (Segunda share 0, promoted flag 1), as the 16 features define it.

Market values: Transfermarkt player_valuations (dated) joined to the announced starting line-ups
(tm_game_lineups), in data/external/2026-11-25_round4/. For each side of a match, using valuations dated strictly
before the match day:
  xi_value     log of the starting XI's total market value (EUR million, plus 1)
  squad_value  log of the total value of the club's 11 most-started players over its previous 10 games
               (known days before the match; does not need the line-up)
  xi_share     share of today's XI who are among those 11 regulars (rotation)
  valued       share of the XI with any earlier valuation
Position-level line-up features (from the same line-ups; positions as listed for that game, in four groups
GK / DEF / MID / ATT), for each side:
  pos_value[g]  log of the group's total market value (EUR million, plus 1)               4 values
  load14[g]     mean minutes the group's starters played in the previous 14 days, all     4 values
                competitions (player-level fixture load)
  attack_form   goals + assists per 90 of today's MID and ATT starters over the previous 365 days (270 minutes
                of shrinkage at zero)
and a per-side context vector for a player-level M1 (load14 by group, the XI's mean minutes over the previous
30 days, log days since the club's previous game, regulars share, coverage mask).
Matches are linked to Transfermarkt games by competition, date and both clubs, never by the score, so no feature
of a match depends on its result (La Liga already has its link in the context file; this rule reproduces it for
every linked La Liga match). Football-data team names are mapped to Transfermarkt clubs once per league, by a
majority over the matches whose (competition, date, score) identifies a single game; the map is identity metadata
(a name and a club), not a feature of any match.

Every season used here is <= 2024/25 unless a caller asks for the test season after the freeze.
"""
from pathlib import Path
from collections import defaultdict
import csv, math
import numpy as np
import pandas as pd
import pilot_check as pc
import build_features as bf
import elo as E

ROOT = Path(__file__).resolve().parents[1]
OTHER = ROOT / 'data' / 'raw' / 'football_data_2026-11-25_other_leagues'
VALUES = ROOT / 'data' / 'external' / '2026-11-25_round4' / 'player_valuations.csv.gz'
LINEUPS = ROOT / 'data' / 'external' / '2026-10-26_round3' / 'tm_game_lineups.csv.gz'
GAMES = ROOT / 'data' / 'external' / '2026-10-22_round2' / 'tm_games.csv.gz'
LEAGUES = {'SP1': 'ES1', 'E0': 'GB1', 'D1': 'L1', 'I1': 'IT1', 'F1': 'FR1'}
OTHER_LEAGUES = ['E0', 'D1', 'I1', 'F1']
VALUE_FIELDS = ['xi_value', 'squad_value', 'xi_share', 'valued']
APPEARANCES = ROOT / 'data' / 'external' / '2026-10-26_round3' / 'tm_appearances.csv.gz'
GROUPS = ['GK', 'DEF', 'MID', 'ATT']
GROUP_OF = {'Goalkeeper': 'GK', 'Centre-Back': 'DEF', 'Right-Back': 'DEF', 'Left-Back': 'DEF', 'Defender': 'DEF',
            'Sweeper': 'DEF', 'Defensive Midfield': 'MID', 'Central Midfield': 'MID', 'Attacking Midfield': 'MID',
            'Right Midfield': 'MID', 'Left Midfield': 'MID', 'midfield': 'MID', 'Centre-Forward': 'ATT',
            'Left Winger': 'ATT', 'Right Winger': 'ATT', 'Second Striker': 'ATT', 'Attack': 'ATT'}
POSITION_FIELDS = [f'pos_value_{g}' for g in GROUPS] + [f'load14_{g}' for g in GROUPS] + ['attack_form']
PCTX_FIELDS = [f'load14_{g}' for g in GROUPS] + ['load30', 'log_rest', 'regulars', 'mask']

def load_league(code, last_season):
    """Finished matches of one league (pilot_check.load format), seasons 2012/13 .. last_season."""
    if code == 'SP1':
        return [m for m in pc.load('SP1') if pc.SEASONS.index(m['season']) <= pc.SEASONS.index(last_season)]
    out = []
    for s in pc.SEASONS[:pc.SEASONS.index(last_season) + 1]:
        path = OTHER / f'{s}_{code}.csv'
        if not path.exists():
            raise FileNotFoundError(path)
        with open(path, encoding='utf-8-sig', errors='replace') as f:
            for r in csv.DictReader(f):
                if r.get('FTR'):
                    out.append({'season': s, 'div': code, 'date': pc.parse_date(r['Date']), 'home': r['HomeTeam'],
                                'away': r['AwayTeam'], 'hg': int(r['FTHG']), 'ag': int(r['FTAG']), 'ftr': r['FTR']})
    return sorted(out, key=lambda m: m['date'])

def form_rows(code, last_season):
    """features_v1-style rows (16 form features, label, score) of one other league, from its own earlier matches."""
    league = load_league(code, last_season)
    form, out = bf.Form(league), []
    for m in league:
        out.append({'league': code, 'season': m['season'], 'split': 'train' if m['season'] != pc.SEASONS[0] else 'warmup',
                    'date': m['date'].isoformat(), 'home': m['home'], 'away': m['away'], 'ftr': m['ftr'],
                    'fthg': m['hg'], 'ftag': m['ag'], **form.row(m['home'], m['away'], m['date'], m['season'])})
        form.add(m)
    return out

def elo_ratings(matches):
    """Pre-match Elo with the frozen settings of elo.py (K, home advantage, 2/3 carry-over, same-day batch update),
    one pool per list of matches. Returns {(season, date, home): (home Elo, away Elo)}."""
    rating, last_season, pre, by_date = defaultdict(lambda: 1500.0), {}, {}, defaultdict(list)
    for m in matches:
        by_date[m['date']].append(m)
    for d in sorted(by_date):
        day = by_date[d]
        for m in day:
            for t in (m['home'], m['away']):
                if last_season.get(t) not in (None, m['season']):
                    rating[t] = 1500 + (rating[t] - 1500) * E.ELO_CARRY
                last_season[t] = m['season']
            pre[(m['season'], d.isoformat(), m['home'])] = (rating[m['home']], rating[m['away']])
        updates = defaultdict(float)
        for m in day:
            rh, ra = rating[m['home']], rating[m['away']]
            exp_h = 1 / (1 + 10 ** ((ra - rh - E.ELO_HOME) / 400))
            res_h = 1.0 if m['hg'] > m['ag'] else 0.5 if m['hg'] == m['ag'] else 0.0
            mult = math.log(abs(m['hg'] - m['ag']) + 1) + 1
            updates[m['home']] += E.ELO_K * mult * (res_h - exp_h)
            updates[m['away']] -= E.ELO_K * mult * (res_h - exp_h)
        for t, u in updates.items():
            rating[t] += u
    return pre

# ---------------------------------------------------------------- market values
class Values:
    """Line-up and squad market-value features; see the module docstring."""
    def __init__(self):
        L = pd.read_csv(LINEUPS, usecols=['date', 'game_id', 'club_id', 'player_id', 'type', 'position'])
        L = L[L.type == 'starting_lineup']
        self.xi = {k: list(g.player_id) for k, g in L.groupby(['game_id', 'club_id'])}
        self.pos = {k: [GROUP_OF.get(x, 'MID') for x in g.position] for k, g in L.groupby(['game_id', 'club_id'])}
        A = pd.read_csv(APPEARANCES, usecols=['date', 'player_id', 'goals', 'assists', 'minutes_played'])
        A = A.sort_values(['player_id', 'date'])
        self.app = {p: (g.date.values.astype(str), np.cumsum(g.minutes_played.values.astype(float)),
                        np.cumsum((g.goals + g.assists).values.astype(float))) for p, g in A.groupby('player_id')}
        self.club_games = {c: g[['date', 'game_id']].drop_duplicates().sort_values('date').values.tolist()
                           for c, g in L.groupby('club_id')}
        V = pd.read_csv(VALUES, usecols=['player_id', 'date', 'market_value_in_eur']).sort_values(['player_id', 'date'])
        self.val = {p: (g.date.values.astype(str), g.market_value_in_eur.values.astype(float)) for p, g in V.groupby('player_id')}
        G = pd.read_csv(GAMES, usecols=['game_id', 'competition_id', 'date', 'home_club_id', 'away_club_id',
                                        'home_club_goals', 'away_club_goals'])
        self.games = G
        self.link = {(r.competition_id, r.date, int(r.home_club_goals), int(r.away_club_goals)): [] for r in G.itertuples()}
        for r in G.itertuples():
            self.link[(r.competition_id, r.date, int(r.home_club_goals), int(r.away_club_goals))].append(
                (r.game_id, r.home_club_id, r.away_club_id))
        self.by_clubs = defaultdict(list)                            # (competition, date, home club, away club) -> games
        for r in G.itertuples():
            self.by_clubs[(r.competition_id, r.date, r.home_club_id, r.away_club_id)].append(r.game_id)

    def value(self, p, d):
        """Latest market value (EUR) of player p dated strictly before day d, or None."""
        if p not in self.val:
            return None
        dates, vals = self.val[p]
        i = np.searchsorted(dates, d) - 1
        return vals[i] if i >= 0 else None

    def side(self, game_id, club, d):
        xi = self.xi.get((game_id, club))
        prev = [g for dd, g in self.club_games.get(club, []) if dd < d][-10:]
        starts = defaultdict(int)
        for g in prev:
            for p in self.xi.get((g, club), ()):
                starts[p] += 1
        regulars = sorted(starts, key=starts.get, reverse=True)[:11]
        reg_vals = [v for v in (self.value(p, d) for p in regulars) if v is not None]
        squad = math.log1p(sum(reg_vals) / 1e6) if reg_vals else np.nan
        if not xi or len(xi) != 11:
            return [np.nan, squad, np.nan, np.nan]
        xv = [self.value(p, d) for p in xi]
        known = [v for v in xv if v is not None]
        fill = np.median(known) if known else 0.0                    # an unvalued starter counts as a typical teammate
        total = sum(v if v is not None else fill for v in xv)
        return [math.log1p(total / 1e6), squad, len(set(xi) & set(regulars)) / 11, len(known) / 11]

    def window(self, p, d, days):
        """(minutes, goals + assists) of player p in [d - days, d)."""
        if p not in self.app:
            return 0.0, 0.0
        dates, mins, ga = self.app[p]
        lo = str((pd.Timestamp(d) - pd.Timedelta(days=days)).date())
        i, j = np.searchsorted(dates, lo), np.searchsorted(dates, d)
        if j == 0:
            return 0.0, 0.0
        return mins[j - 1] - (mins[i - 1] if i else 0.0), ga[j - 1] - (ga[i - 1] if i else 0.0)

    def positions(self, game_id, club, d):
        """(9 position features, 8 context values) of one side; NaN features and a zero mask if no XI."""
        xi, grp = self.xi.get((game_id, club)), self.pos.get((game_id, club))
        prev = [(dd, g) for dd, g in self.club_games.get(club, []) if dd < d]
        rest = (pd.Timestamp(d) - pd.Timestamp(prev[-1][0])).days if prev else 14
        starts = defaultdict(int)
        for _, g in prev[-10:]:
            for p in self.xi.get((g, club), ()):
                starts[p] += 1
        if not xi or len(xi) != 11:
            return [np.nan] * len(POSITION_FIELDS), [0.0] * (len(PCTX_FIELDS) - 1) + [0.0]
        vals = [self.value(p, d) for p in xi]
        known = [v for v in vals if v is not None]
        fill = np.median(known) if known else 0.0
        vals = [v if v is not None else fill for v in vals]
        m14 = [self.window(p, d, 14)[0] for p in xi]
        m30 = [self.window(p, d, 30)[0] for p in xi]
        by = {g: [i for i, x in enumerate(grp) if x == g] for g in GROUPS}
        pos_value = [math.log1p(sum(vals[i] for i in by[g]) / 1e6) for g in GROUPS]
        load14 = [float(np.mean([m14[i] for i in by[g]])) if by[g] else 0.0 for g in GROUPS]
        att = by['MID'] + by['ATT']
        w = [self.window(xi[i], d, 365) for i in att]
        form = 90 * sum(x[1] for x in w) / (sum(x[0] for x in w) + 270 * max(len(att), 1))
        regulars = set(sorted(starts, key=starts.get, reverse=True)[:11])
        ctx = load14 + [float(np.mean(m30)), math.log1p(min(rest, 14)), len(set(xi) & regulars) / 11, 1.0]
        return pos_value + load14 + [form], ctx

    def match_positions(self, code, m, teams):
        """Home then away: 18 position features and 2 x 8 player-level context values (mask 0 if unlinked)."""
        g, hc, ac = self.game(code, m, teams)
        if g is None:
            return [np.nan] * (2 * len(POSITION_FIELDS)), [0.0] * (2 * len(PCTX_FIELDS))
        (fh, ch), (fa, ca) = self.positions(g, hc, m['date']), self.positions(g, ac, m['date'])
        return fh + fa, ch + ca

    def team_map(self, code, rows):
        """football-data team name -> Transfermarkt club id for one league: majority over the matches whose
        (competition, date, score) identifies a single Transfermarkt game."""
        votes = defaultdict(lambda: defaultdict(int))
        for m in rows:
            c = self.link.get((LEAGUES[code], m['date'], int(m['fthg']), int(m['ftag'])), [])
            if len(c) == 1:
                votes[m['home']][c[0][1]] += 1
                votes[m['away']][c[0][2]] += 1
        return {name: max(v, key=v.get) for name, v in votes.items()}

    def match(self, code, m, teams):
        """[home 4 features, away 4 features] for a football-data match, linked by competition, date and both
        clubs (teams = team_map(code, ...)); NaNs if it cannot be linked."""
        g, hc, ac = self.game(code, m, teams)
        if g is None:
            return [np.nan] * 8
        return self.side(g, hc, m['date']) + self.side(g, ac, m['date'])

    def game(self, code, m, teams):
        """(Transfermarkt game id or None, home club, away club) of a football-data match: the single game of that
        competition on that date between the two mapped clubs. The score is not used."""
        hc, ac = teams.get(m['home']), teams.get(m['away'])
        cands = self.by_clubs.get((LEAGUES[code], m['date'], hc, ac), []) if hc is not None and ac is not None else []
        return (cands[0] if len(cands) == 1 else None), hc, ac
