"""Build the 16-d pre-match feature table for the basic system (one row per La Liga match).

Each team's form uses only matches on strictly earlier dates, rolling across seasons; Segunda (SP2) matches
extend histories so promoted teams have real recent form. Values are per-match averages over the window.
The rolling records live in `Form`, which predict.py reuses to build the same 16 values for any pair of teams.
"""
from pathlib import Path
import csv
from collections import defaultdict
import pilot_check as pc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'processed' / 'features_v1.csv'
FEATURES = ['h_pts5', 'h_gf5', 'h_ga5', 'h_home_pts5', 'h_home_gf5', 'h_home_ga5',
            'a_pts5', 'a_gf5', 'a_ga5', 'a_away_pts5', 'a_away_gf5', 'a_away_ga5',
            'h_sp2_share5', 'a_sp2_share5', 'h_promoted', 'a_promoted']

def summary(rows):
    # rows: list of (points, goals_for, goals_against, division) for the last five matches
    if not rows:
        return 0.0, 0.0, 0.0, 0.0
    n = len(rows)
    return (sum(r[0] for r in rows) / n, sum(r[1] for r in rows) / n, sum(r[2] for r in rows) / n,
            sum(r[3] == 'SP2' for r in rows) / n)

class Form:
    """Each team's results so far, and the pre-match records computed from them.

    add(match) records a finished SP1 or SP2 match; row(home, away, date, season) returns the 16 feature values of a
    fixture from the recorded matches on strictly earlier dates: per-match points, goals for and goals against over
    the last five matches and over the last five at the same venue (home side at home, away side away), the share of
    those last five played in the Segunda, and whether the team was absent from the previous La Liga season."""
    def __init__(self, league):
        self.teams_by_season = defaultdict(set)       # La Liga membership per season (fixture lists only)
        for m in league:
            self.teams_by_season[m['season']] |= {m['home'], m['away']}
        self.history = defaultdict(list)              # team -> [(date, pts, gf, ga, div)]
        self.venue = {'home': defaultdict(list), 'away': defaultdict(list)}

    def add(self, m):
        d = m['date']
        hp = 3 if m['hg'] > m['ag'] else 1 if m['hg'] == m['ag'] else 0
        ap = 3 if m['ag'] > m['hg'] else 1 if m['hg'] == m['ag'] else 0
        self.history[m['home']].append((d, hp, m['hg'], m['ag'], m['div']))
        self.history[m['away']].append((d, ap, m['ag'], m['hg'], m['div']))
        self.venue['home'][m['home']].append((d, hp, m['hg'], m['ag'], m['div']))
        self.venue['away'][m['away']].append((d, ap, m['ag'], m['hg'], m['div']))

    def last(self, team, d, side=None, n=5):
        """The team's last n matches before date d as (date, points, goals for, goals against, division); with
        `side` ('home' or 'away') only its matches at that venue."""
        source = self.history if side is None else self.venue[side]
        return [x for x in source[team] if x[0] < d][-n:]

    def row(self, home, away, d, season):
        prev = pc.SEASONS[pc.SEASONS.index(season) - 1] if season != pc.SEASONS[0] else None
        row = {}
        for side, key, team in (('home', 'h', home), ('away', 'a', away)):
            pts, gf, ga, sp2 = summary([x[1:] for x in self.last(team, d)])
            vpts, vgf, vga, _ = summary([x[1:] for x in self.last(team, d, side)])
            row.update({f'{key}_pts5': pts, f'{key}_gf5': gf, f'{key}_ga5': ga,
                        f'{key}_{side}_pts5': vpts, f'{key}_{side}_gf5': vgf, f'{key}_{side}_ga5': vga,
                        f'{key}_sp2_share5': sp2,
                        f'{key}_promoted': float(prev is not None and team not in self.teams_by_season[prev])})
        return row

def main():
    league = pc.load('SP1')
    tier2 = pc.load('SP2')
    form = Form(league)
    out = []
    for m in sorted(league + tier2, key=lambda x: x['date']):
        if m['div'] == 'SP1':
            out.append({'season': m['season'], 'split': pc.SPLIT[m['season']], 'date': m['date'].isoformat(),
                        'home': m['home'], 'away': m['away'], 'ftr': m['ftr'], 'fthg': m['hg'], 'ftag': m['ag'],
                        **form.row(m['home'], m['away'], m['date'], m['season'])})
        form.add(m)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(len(out), 'rows ->', OUT)

if __name__ == '__main__':
    main()
