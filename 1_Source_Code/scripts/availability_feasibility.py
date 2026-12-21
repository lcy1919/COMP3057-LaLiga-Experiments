"""Feasibility check for pre-match squad availability features (La Liga 2020/21-2025/26).

Checks: round-to-match mapping, injury records vs official lineups, sendings-off vs next-match
participation, hindsight edits in injury details, and a training-only signal check. No model is trained.
Leakage rule: features use only the club's previous league match (its status records and sendings-off),
never the status recorded for the match being predicted. Histories run across seasons.
"""
from pathlib import Path
import csv, gzip, io, json
from collections import Counter, defaultdict
from pilot_check import SPLIT

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / 'data' / 'external' / '2026-10-22_round2'
R3 = ROOT / 'data' / 'external' / '2026-10-26_round3'
OUT = R3 / 'availability_feasibility.json'
SEASONS = ['2020', '2021', '2022', '2023', '2024', '2025']
FD_CODE = {'2020': '2021', '2021': '2122', '2022': '2223', '2023': '2324', '2024': '2425', '2025': '2526'}
IMPORTANCE_WINDOW = 10

def sent_off(yellow, red):
    # Transfermarkt records a second-yellow dismissal as two yellows and no red.
    return red > 0 or yellow >= 2

def gz_rows(path):
    return csv.DictReader(io.TextIOWrapper(gzip.open(path), encoding='utf-8'))

def load_games():
    games = {}
    for g in gz_rows(R2 / 'tm_games.csv.gz'):
        if g['competition_id'] == 'ES1' and g['season'] in SEASONS:
            games[g['game_id']] = {'season': g['season'], 'round': g['round'].split('.')[0].strip(),
                                   'date': g['date'], 'home': g['home_club_id'], 'away': g['away_club_id'],
                                   'hg': int(g['home_club_goals']), 'ag': int(g['away_club_goals'])}
    return games

def load_availability():
    status, detail, clubs = {}, defaultdict(list), set()
    for season in SEASONS:
        for f in sorted((R3 / 'availability' / season).glob('*.json')):
            d = json.loads(f.read_text(encoding='utf-8'))
            club = str(d['tmId'])
            clubs.add((season, club))
            for comp in d['competitions']:
                if comp['code'] != 'ES1':
                    continue
                for p in comp['players']:
                    for m in p['matches']:
                        status[(season, club, m['round'], str(p['tmId']))] = m['status']
                        if m['status'] == 'injured' and m.get('detail'):
                            detail[(season, club, str(p['tmId']))].append((int(m['round']), m['detail']))
    return status, detail, clubs

def absence_weights(games, club_games, status, lineup, cards):
    """(injured, suspended) weight per (game, club) from the club's previous league match only (any season):
    players recorded injured there, plus players sent off there, weighted by start share in the 10 prior
    games with lineups. Nothing recorded for the game being predicted is read."""
    features = {}
    for club, seq in club_games.items():
        for i, (date, gid) in enumerate(seq):
            prior = [g for _, g in seq[max(0, i - IMPORTANCE_WINDOW):i] if (g, club) in lineup]
            starts = Counter(p for g in prior for p, t in lineup[(g, club)].items() if t == 'starting_lineup')
            share = {p: n / len(prior) for p, n in starts.items()} if prior else {}
            injured_w = suspended_w = 0.0
            if i > 0:
                prev = seq[i - 1][1]
                prev_key = (games[prev]['season'], club, games[prev]['round'])
                for p, w in share.items():
                    # a suspension recorded last match has been served; only injuries carry over
                    if status.get(prev_key + (p,)) == 'injured':
                        injured_w += w
                    if sent_off(*cards.get((prev, club, p), (0, 0))):
                        suspended_w += w
            features[(gid, club)] = (round(injured_w, 4), round(suspended_w, 4))
    return features

def club_sequences(games):
    club_games = defaultdict(list)                       # club -> league games across all seasons, by date
    for gid, g in games.items():
        for side in ('home', 'away'):
            club_games[g[side]].append((g['date'], gid))
    for k in club_games:
        club_games[k].sort()
    return club_games

def load_lineups(games):
    lineup = defaultdict(dict)
    for row in gz_rows(R3 / 'tm_game_lineups.csv.gz'):
        if row['game_id'] in games:
            lineup[(row['game_id'], row['club_id'])][row['player_id']] = row['type']
    return lineup

def load_cards(games):
    cards = {}
    for a in gz_rows(R3 / 'tm_appearances.csv.gz'):
        if a['game_id'] in games:
            cards[(a['game_id'], a['player_club_id'], a['player_id'])] = (int(a['yellow_cards']), int(a['red_cards']))
    return cards

def main():
    games = load_games()
    status, detail, clubs = load_availability()
    by_club_round = {(g['season'], g[side], g['round']): gid for gid, g in games.items() for side in ('home', 'away')}
    club_games = club_sequences(games)

    # 1 mapping coverage: does every league game have availability rows for both clubs at that round?
    rounds_with_status = {(s, c, r) for (s, c, r, _) in status}
    cover = Counter()
    for gid, g in games.items():
        both = all((g['season'], g[side], g['round']) in rounds_with_status for side in ('home', 'away'))
        cover[(g['season'], both)] += 1

    # 2 official lineups for the same games
    lineup = load_lineups(games)
    conflict = Counter()
    for (season, club, rnd, pid), st in status.items():
        gid = by_club_round.get((season, club, rnd))
        if not gid or (gid, club) not in lineup:
            continue
        in_lineup = pid in lineup[(gid, club)]
        if st == 'injured':
            conflict['injured_total'] += 1
            conflict['injured_but_in_lineup'] += in_lineup
        if st == 'starting':
            conflict['starting_total'] += 1
            conflict['starting_and_in_starting_lineup'] += lineup[(gid, club)].get(pid) == 'starting_lineup'

    # 3 sendings-off (straight red or second yellow) vs participation in the club's next league game
    cards = load_cards(games)
    position = {club: {gid: i for i, (_, gid) in enumerate(seq)} for club, seq in club_games.items()}
    reds = Counter()
    for (gid, club, pid), (y, r) in cards.items():
        if not sent_off(y, r) or club not in position:
            continue
        seq, idx = club_games[club], position[club][gid]
        if idx + 1 >= len(seq):
            continue
        nxt = seq[idx + 1][1]
        kind = 'red' if r > 0 else 'second_yellow'
        reds[kind + '_with_next_game'] += 1
        reds[kind + '_absent_from_next_lineup'] += pid not in lineup.get((nxt, club), {})
        st = status.get((games[nxt]['season'], club, games[nxt]['round'], pid))
        reds['next_status_' + str(st)] += 1

    # 4 hindsight: one injury spell with an identical "return expected" text in every round
    spells = Counter()
    for key, rows in detail.items():
        rows.sort()
        run = [rows[0]]
        for prev, cur in zip(rows, rows[1:]):
            if cur[0] == prev[0] + 1:
                run.append(cur)
                continue
            if len(run) >= 3:
                spells['spells_ge_3_rounds'] += 1
                spells['identical_detail_every_round'] += len({d for _, d in run}) == 1
            run = [cur]
        if len(run) >= 3:
            spells['spells_ge_3_rounds'] += 1
            spells['identical_detail_every_round'] += len({d for _, d in run}) == 1

    # 5 pre-match absence weight
    features = absence_weights(games, club_games, status, lineup, cards)

    # 6 training-only signal: home result by home-minus-away absence weight
    signal = defaultdict(Counter)
    feature_rows = []
    for gid, g in games.items():
        fh, fa = features.get((gid, g['home'])), features.get((gid, g['away']))
        if fh is None or fa is None:
            continue
        code = FD_CODE[g['season']]
        diff = (fh[0] + fh[1]) - (fa[0] + fa[1])
        feature_rows.append({'tm_game_id': gid, 'season_code': code, 'date': g['date'],
                             'home_injured_weight': fh[0], 'home_suspended_weight': fh[1],
                             'away_injured_weight': fa[0], 'away_suspended_weight': fa[1]})
        if SPLIT[code] != 'train':
            continue
        bucket = 'home_more_absent(diff>=1)' if diff >= 1 else 'away_more_absent(diff<=-1)' if diff <= -1 else 'similar'
        res = 'H' if g['hg'] > g['ag'] else 'A' if g['hg'] < g['ag'] else 'D'
        signal[bucket][res] += 1
        signal[bucket]['n'] += 1

    test_heavy = sum(1 for r in feature_rows if r['season_code'] == '2526' and max(
        r['home_injured_weight'] + r['home_suspended_weight'], r['away_injured_weight'] + r['away_suspended_weight']) >= 1)
    with open(R3 / 'absence_features.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(feature_rows[0]))
        w.writeheader()
        w.writerows(sorted(feature_rows, key=lambda r: r['date']))

    report = {
        'checked_date_local': '2026-10-26',
        'purpose': 'feasibility of pre-match absence features; training split used for the signal check only',
        'games': len(games),
        'both_clubs_have_round_status': {s: {'yes': cover[(s, True)], 'no': cover[(s, False)]} for s in SEASONS},
        'lineup_consistency': dict(conflict),
        'red_card_follow_up': dict(reds),
        'injury_detail_hindsight': dict(spells),
        'status_suspended_recorded_by_season': {s: sum(1 for k, v in status.items() if k[0] == s and v == 'suspended') for s in SEASONS},
        'train_result_by_absence_gap': {k: dict(v) for k, v in signal.items()},
        'test_matches_with_a_team_absence_weight_ge_1': test_heavy,
        'feature_rows': len(feature_rows),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
