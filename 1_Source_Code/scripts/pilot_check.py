"""Pilot check for the proposal: label shares, history coverage and the two prescribed simple baselines.

No neural model is trained here. Split: 2012/13 warm-up, 2013/14-2023/24 train, 2024/25 validation, 2025/26 test.
Segunda (SP2) matches only extend team histories, so promoted teams keep real recent form; they are never labels.
"""
from pathlib import Path
import csv, json, math
from datetime import datetime
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw' / 'football_data_2026-10-22'
RAW_EXTRA = ROOT / 'data' / 'raw' / 'football_data_2026-10-26_extra'
OUT = ROOT / 'data' / 'pilot_check_2026-10-26.json'
# 2026/27 is the ongoing season, kept as a blind forward test: only counts and coverage are reported, never labels.
SEASONS = ['1213', '1314', '1415', '1516', '1617', '1718', '1819', '1920',
           '2021', '2122', '2223', '2324', '2425', '2526', '2627']
SPLIT = {s: 'train' for s in SEASONS}
SPLIT.update({'1213': 'warmup', '2425': 'val', '2526': 'test', '2627': 'forward'})
# Single source for every script: models fit on TRAIN_SEASONS minus the last, early-stop on that last season.
TRAIN_SEASONS = [s for s in SEASONS if SPLIT[s] == 'train']
EARLY_STOP_SEASON = TRAIN_SEASONS[-1]
VAL_SEASON = next(s for s in SEASONS if SPLIT[s] == 'val')
CLASSES = ['H', 'D', 'A']

def parse_date(s):
    for fmt in ('%d/%m/%Y', '%d/%m/%y'):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    raise ValueError(s)

def load(div='SP1'):
    matches = []
    for code in SEASONS:
        path = RAW / f'{code}_{div}.csv'
        if not path.exists():
            path = RAW_EXTRA / f'{code}_{div}.csv'
        with open(path, encoding='utf-8-sig', errors='replace') as f:
            for r in csv.DictReader(f):
                if not r.get('FTR'):
                    continue
                matches.append({'season': code, 'div': div, 'date': parse_date(r['Date']),
                                'home': r['HomeTeam'], 'away': r['AwayTeam'],
                                'hg': int(r['FTHG']), 'ag': int(r['FTAG']), 'ftr': r['FTR']})
    return sorted(matches, key=lambda m: m['date'])

def history_coverage(matches, tier2):
    # Only matches on strictly earlier dates count, so same-day results are never visible.
    played, home_played, away_played = defaultdict(list), defaultdict(list), defaultdict(list)
    teams_by_season = defaultdict(set)
    for m in matches:
        teams_by_season[m['season']] |= {m['home'], m['away']}
    cov = defaultdict(Counter)
    for m in sorted(matches + tier2, key=lambda m: m['date']):
        s, d = m['season'], m['date']
        if m['div'] == 'SP1':
            prev = SEASONS[SEASONS.index(s) - 1] if s != SEASONS[0] else None
            c = cov[SPLIT[s]]
            c['matches'] += 1
            last5 = {side: [x for x in played[m[side]] if x[0] < d][-5:] for side in ('home', 'away')}
            h_home = sum(x < d for x in home_played[m['home']]) >= 5
            a_away = sum(x < d for x in away_played[m['away']]) >= 5
            c['both_have_5_prior_matches'] += all(len(v) == 5 for v in last5.values())
            c['both_have_5_prior_venue_matches'] += h_home and a_away
            c['last5_includes_segunda'] += any(t == 'SP2' for v in last5.values() for _, t in v)
            if prev and ({m['home'], m['away']} - teams_by_season[prev]):
                c['involves_promoted_team'] += 1
        played[m['home']].append((d, m['div'])); played[m['away']].append((d, m['div']))
        home_played[m['home']].append(d); away_played[m['away']].append(d)
    return {k: dict(v) for k, v in cov.items()}

def scores(y_true, probs):
    pred = [CLASSES[max(range(3), key=lambda i: p[i])] for p in probs]
    n = len(y_true)
    acc = sum(p == t for p, t in zip(pred, y_true)) / n
    f1s, recall = {}, {}
    for c in CLASSES:
        tp = sum(p == c and t == c for p, t in zip(pred, y_true))
        fp = sum(p == c and t != c for p, t in zip(pred, y_true))
        fn = sum(p != c and t == c for p, t in zip(pred, y_true))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s[c] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        recall[c] = rec
    eps = 1e-12
    logloss = -sum(math.log(max(p[CLASSES.index(t)], eps)) for p, t in zip(probs, y_true)) / n
    brier = sum(sum((p[i] - (CLASSES[i] == t)) ** 2 for i in range(3)) for p, t in zip(probs, y_true)) / n
    confusion = {t: {p: sum(a == p and b == t for a, b in zip(pred, y_true)) for p in CLASSES} for t in CLASSES}
    return {'accuracy': round(acc, 4), 'macro_f1': round(sum(f1s.values()) / 3, 4),
            'recall': {k: round(v, 4) for k, v in recall.items()},
            'log_loss': round(logloss, 4), 'brier': round(brier, 4), 'confusion_true_by_pred': confusion}

def goal_stats(rows):
    goals = [m['hg'] for m in rows] + [m['ag'] for m in rows]
    mean = sum(goals) / len(goals)
    var = sum((g - mean) ** 2 for g in goals) / len(goals)
    draws = Counter(f"{m['hg']}-{m['ag']}" for m in rows if m['ftr'] == 'D')
    return {'mean_goals_per_team': round(mean, 3), 'variance_over_mean': round(var / mean, 3),
            'draw_scorelines': dict(draws.most_common(4)),
            'share_of_draws_0_0_or_1_1': round((draws['0-0'] + draws['1-1']) / sum(draws.values()), 4)}

def schedule_subsets(season):
    # Counts use only the recorded multi-competition calendar; its completeness is not yet verified.
    path = ROOT / 'data' / 'external' / '2026-10-22_round2' / 'laliga_external_schedule_pilot.csv'
    with open(path, encoding='utf-8-sig') as f:         # build_external_pilot.py writes a BOM
        rows = [r for r in csv.DictReader(f) if r['season_code'] == season]
    gap = lambda r, side: int(r[side + '_recorded_calendar_gap_days']) if r[side + '_recorded_calendar_gap_days'] else None
    short = sum(any(g is not None and g <= 3 for g in (gap(r, 'home'), gap(r, 'away'))) for r in rows)
    diff = sum(gap(r, 'home') is not None and gap(r, 'away') is not None
               and abs(gap(r, 'home') - gap(r, 'away')) >= 2 for r in rows)
    return {'season': season, 'linked_matches': len(rows), 'either_team_rest_le_3_days': short,
            'rest_gap_ge_2_days': diff}

if __name__ == '__main__':
    import sys
    # Test-season labels are only scored with --final, once every design choice is frozen.
    final = '--final' in sys.argv
    matches = load()
    tier2 = load('SP2')
    train = [m for m in matches if SPLIT[m['season']] == 'train']
    val = [m for m in matches if SPLIT[m['season']] == 'val']
    test = [m for m in matches if SPLIT[m['season']] == 'test']
    freq = Counter(m['ftr'] for m in train)
    train_share = [freq[c] / len(train) for c in CLASSES]
    majority = CLASSES[max(range(3), key=lambda i: train_share[i])]
    one_hot = [1.0 if c == majority else 0.0 for c in CLASSES]
    y_val = [m['ftr'] for m in val]
    labelled = ['train', 'val', 'test'] if final else ['train', 'val']
    report = {
        'checked_date_local': '2026-10-26',
        'purpose': 'pilot data check; simple baselines only, no neural model trained',
        'test_labels_scored': final,
        'segunda_history_rows': len(tier2),
        'label_share_by_split': {s: {c: round(v / sum(cnt.values()), 4) for c, v in cnt.items()}
                                 for s, cnt in ((s, Counter(m['ftr'] for m in matches if SPLIT[m['season']] == s))
                                                for s in labelled)},
        'rows_by_split': dict(Counter(SPLIT[m['season']] for m in matches)),
        'history_coverage': history_coverage(matches, tier2),
        'train_goal_stats': goal_stats(train),
        'train_class_share': dict(zip(CLASSES, [round(x, 4) for x in train_share])),
        'val_majority_baseline': scores(y_val, [one_hot] * len(val)),
        'val_frequency_baseline': scores(y_val, [train_share] * len(val)),
        'test_schedule_subsets': schedule_subsets('2526'),          # inputs only, no labels
        'forward_test': {'matches': sum(m['season'] == '2627' for m in matches),
                         'date_min': str(min(m['date'] for m in matches if m['season'] == '2627')),
                         'date_max': str(max(m['date'] for m in matches if m['season'] == '2627')),
                         'promoted_teams': sorted({t for m in matches if m['season'] == '2627' for t in (m['home'], m['away'])}
                                                  - {t for m in matches if m['season'] == '2526' for t in (m['home'], m['away'])})},
    }
    if final:
        y_test = [m['ftr'] for m in test]
        report['test_majority_baseline'] = scores(y_test, [one_hot] * len(test))
        report['test_frequency_baseline'] = scores(y_test, [train_share] * len(test))
        report['test_majority_baseline']['log_loss'] = None
    # The one-hot majority predictor has infinite log loss in principle; report it as not applicable.
    report['val_majority_baseline']['log_loss'] = None
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=1))
