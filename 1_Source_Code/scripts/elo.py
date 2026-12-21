"""Pre-match Elo (settings frozen by configs/preregistration_addendum_2026-11-03.md) and the Elo context file.

The Elo encoder comparator feeds Elo through the M1 encoder by occupying the two absence slots of context_v2
(susp_w = Elo/100, susp_ok = 1; inj slots empty). Because of that, an Elo spec must never drop the 'absence' group:
run(spec) is the only entry point for specs with context 'elo' and refuses such a spec instead of silently
zeroing Elo.
"""
from pathlib import Path
from collections import defaultdict
import csv, math
import pilot_check as pc
import train_m1 as m1
import oos

ROOT = Path(__file__).resolve().parents[1]
ELO = ROOT / 'data' / 'processed' / 'context_v2_elo.csv'
ELO_K, ELO_HOME, ELO_CARRY = 20.0, 60.0, 2 / 3

def read_v2():
    with open(m1.CTX, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return rows, list(rows[0])

def write_ctx(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def ratings(last_season=None):
    """Pre-match Elo from all earlier SP1/SP2 results (both tiers share one pool); ratings are updated only after
    every match of a date, so a match never sees its own or same-day results. Season start: 2/3 carried over.
    Returns {(season, date, home): (home Elo, away Elo)}; reads the raw results only and writes nothing.
    last_season: ignore every later season (a match's rating never depends on later matches, so the ratings of the
    remaining matches are unchanged)."""
    keep = set(pc.SEASONS if last_season is None else pc.SEASONS[:pc.SEASONS.index(last_season) + 1])
    matches = sorted([m for m in pc.load('SP1') + pc.load('SP2') if m['season'] in keep], key=lambda m: m['date'])
    rating, last_season, pre = defaultdict(lambda: 1500.0), {}, {}
    by_date = defaultdict(list)
    for m in matches:
        by_date[m['date']].append(m)
    for d in sorted(by_date):
        day = by_date[d]
        for m in day:
            for t in (m['home'], m['away']):
                if last_season.get(t) not in (None, m['season']):
                    rating[t] = 1500 + (rating[t] - 1500) * ELO_CARRY
                last_season[t] = m['season']
            pre[(m['season'], d.isoformat(), m['home'])] = (rating[m['home']], rating[m['away']])
        updates = defaultdict(float)
        for m in day:
            rh, ra = rating[m['home']], rating[m['away']]
            exp_h = 1 / (1 + 10 ** ((ra - rh - ELO_HOME) / 400))
            res_h = 1.0 if m['hg'] > m['ag'] else 0.5 if m['hg'] == m['ag'] else 0.0
            mult = math.log(abs(m['hg'] - m['ag']) + 1) + 1
            updates[m['home']] += ELO_K * mult * (res_h - exp_h)
            updates[m['away']] -= ELO_K * mult * (res_h - exp_h)
        for t, u in updates.items():
            rating[t] += u
    return pre

def build_elo():
    """Write the Elo context file from ratings() and return the ratings."""
    pre = ratings()
    rows, fields = read_v2()
    for r in rows:
        eh, ea = pre[(r['season'], r['date'], r['home'])]
        for p, e in (('h_', eh), ('a_', ea)):
            r[p + 'susp_w'], r[p + 'susp_ok'] = round(e / 100, 4), 1
            r[p + 'inj_w'], r[p + 'inj_ok'] = '', 0
    write_ctx(ELO, rows, fields)
    return pre

def check(spec):
    s = oos.full_spec(spec)
    if s['context'] == 'elo' and s['drop'] and 'absence' in s['drop'].split('+'):
        raise ValueError(f"Elo occupies the absence slots; drop='{s['drop']}' would zero it: {spec}")

def run(spec, **kw):
    """oos.run for a spec that may use the Elo context; registers the context and refuses specs that zero Elo."""
    check(spec)
    oos.CONTEXTS['elo'] = ELO
    return oos.run(spec, **kw)
