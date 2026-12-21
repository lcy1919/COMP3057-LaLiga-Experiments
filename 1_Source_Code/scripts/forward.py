"""2026/27 forward test (preregistration addendum 2, section 6): the frozen system predicts La Liga rounds before
they are played, every prediction file is hashed into a log at once, and only logged predictions are scored later.

  forward.py download          fetch the current 2026/27 SP1/SP2 results and the upcoming fixtures from
                               football-data.co.uk into data/raw/football_data_forward/<date>/ (with audit.json)
  forward.py predict           predict every upcoming SP1 fixture in the newest download whose kickoff is still ahead;
                               writes data/results/forward/<first kickoff date>_<generated>.csv and appends its
                               SHA-256 and generation time to configs/forward_log.jsonl
  forward.py retro             the same for the 2026/27 matches played before the design was frozen, marked
                               "retro" (addendum 2: these are not blind)
  forward.py score             score the logged predictions against the newest results: blind ones (generated before
                               kickoff) and retro ones separately; writes data/results/forward/forward_score.json

Systems: the four preregistered variants, each the final 5-seed ensemble (fit 2013/14-2023/24, early-stop on 2024/25),
with the frozen final draw thresholds. B+M1+M2 is the frozen system; B is the reference. The Transfermarkt calendar
ends in July 2026, so the M1 coverage mask is 0 for every 2026/27 fixture and B+M1 falls back to the basic path: the
forward test checks that fall-back, not M1 itself. E* does not take part (addendum 4). Pre-match records come from
results on strictly earlier dates only, now including the newest 2026/27 results.

Needs configs/frozen.json and the recorded main test result (predict.py refuses 2026/27 dates before that).
"""
from pathlib import Path
from datetime import datetime, timezone, date
from zoneinfo import ZoneInfo
import csv, hashlib, io, json, sys, urllib.request
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw' / 'football_data_forward'
OUT = ROOT / 'data' / 'results' / 'forward'
LOG = ROOT / 'configs' / 'forward_log.jsonl'
SEASON = '2627'
URLS = {'2627_SP1.csv': 'https://www.football-data.co.uk/mmz4281/2627/SP1.csv',
        '2627_SP2.csv': 'https://www.football-data.co.uk/mmz4281/2627/SP2.csv',
        'fixtures.csv': 'https://www.football-data.co.uk/fixtures.csv'}
UK = ZoneInfo('Europe/London')                       # football-data.co.uk gives kickoff times in UK time
VARIANTS = ['B', 'B+M1', 'B+M2', 'B+M1+M2']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def now_utc():
    return datetime.now(timezone.utc)

# ---------------------------------------------------------------- data
def download():
    folder = RAW / now_utc().strftime('%Y-%m-%d_%H%M')
    folder.mkdir(parents=True, exist_ok=False)
    audit = {'downloaded_utc': now_utc().isoformat(timespec='seconds'), 'files': {}}
    for name, url in URLS.items():
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (course project data download)'})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        (folder / name).write_bytes(data)
        audit['files'][name] = {'url': url, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        print(f'  {name}: {len(data)} bytes')
    (folder / 'audit.json').write_text(json.dumps(audit, indent=1), encoding='utf-8')
    print('saved to', folder.relative_to(ROOT))

def newest():
    folders = sorted(p for p in RAW.glob('*') if (p / 'audit.json').exists()) if RAW.exists() else []
    if not folders:
        sys.exit('no forward download yet: run forward.py download')
    return folders[-1]

def read_results(path, div):
    """Finished matches of one downloaded season file, in pilot_check.load's format."""
    import pilot_check as pc
    out = []
    with open(path, encoding='utf-8-sig', errors='replace') as f:
        for r in csv.DictReader(f):
            if r.get('FTR') and r.get('HomeTeam'):
                out.append({'season': SEASON, 'div': div, 'date': pc.parse_date(r['Date']), 'home': r['HomeTeam'],
                            'away': r['AwayTeam'], 'hg': int(r['FTHG']), 'ag': int(r['FTAG']), 'ftr': r['FTR']})
    return out

def use_newest_results(folder):
    """Make predict.py build records from the frozen result files with 2026/27 replaced by the newest download."""
    import predict as P, pilot_check as pc
    league = [m for m in pc.load('SP1') if m['season'] != SEASON] + read_results(folder / '2627_SP1.csv', 'SP1')
    tier2 = [m for m in pc.load('SP2') if m['season'] != SEASON] + read_results(folder / '2627_SP2.csv', 'SP2')
    P._RESULTS['league'] = sorted(league, key=lambda m: m['date'])
    P._RESULTS['all'] = sorted(league + tier2, key=lambda m: m['date'])
    return P._RESULTS['league']

def fixtures(folder):
    """Upcoming SP1 fixtures of the download: (kickoff in UTC, date, home, away)."""
    import pilot_check as pc
    out = []
    with open(folder / 'fixtures.csv', encoding='utf-8-sig', errors='replace') as f:
        for r in csv.DictReader(f):
            if r.get('Div') != 'SP1':
                continue
            d = pc.parse_date(r['Date'])
            hh, mm = (int(x) for x in (r.get('Time') or '23:59').split(':'))
            kick = datetime(d.year, d.month, d.day, hh, mm, tzinfo=UK).astimezone(timezone.utc)
            out.append((kick, d, r['HomeTeam'], r['AwayTeam']))
    return sorted(out)

# ---------------------------------------------------------------- predictions
def frozen_time():
    import final_test as F
    if not F.FROZEN.exists():
        sys.exit('configs/frozen.json does not exist: the forward test starts after the freeze')
    F.load_frozen()
    return datetime.fromtimestamp(F.FROZEN.stat().st_mtime, timezone.utc)

def predict_rows(matches, kind):
    """One CSV row per fixture and variant: probabilities, argmax and draw-rule predictions."""
    import predict as P
    rows, generated = [], now_utc().isoformat(timespec='seconds')
    for kick, d, home, away in matches:
        for v in VARIANTS:
            r = P.predict_match(home, away, d, v)
            p = r['probabilities']
            rows.append({'kind': kind, 'kickoff_utc': kick.isoformat(timespec='minutes'), 'date': d.isoformat(),
                         'home': home, 'away': away, 'variant': v, 'p_H': p['H'], 'p_D': p['D'], 'p_A': p['A'],
                         'predicted': r['predicted'], 'predicted_draw_rule': r['predicted_with_draw_rule'],
                         'delta': r['delta'], 'generated_utc': generated})
        print(f'  {d} {home} v {away}', flush=True)
    return rows

def write_logged(rows, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{stem}_{now_utc().strftime("%Y%m%dT%H%M%SZ")}.csv'
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    entry = {'file': path.relative_to(ROOT).as_posix(), 'sha256': sha(path), 'logged_utc': now_utc().isoformat(timespec='seconds'),
             'kind': rows[0]['kind'], 'matches': len(rows) // len(VARIANTS)}
    with open(LOG, 'a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(entry) + '\n')
    print('wrote', entry['file'], 'and logged its hash in', LOG.relative_to(ROOT))

def predict_upcoming():
    frozen_time()
    folder = newest()
    use_newest_results(folder)
    now = now_utc()
    up = [m for m in fixtures(folder) if m[0] > now]
    if not up:
        sys.exit(f'no upcoming SP1 fixture in {folder.name}; download again closer to the next round')
    print(f'{len(up)} upcoming fixtures from {folder.name}:')
    write_logged(predict_rows(up, 'blind'), up[0][1].isoformat())

def predict_retro():
    t = frozen_time()
    folder = newest()
    league = use_newest_results(folder)
    played = [(datetime(m['date'].year, m['date'].month, m['date'].day, tzinfo=timezone.utc), m['date'], m['home'], m['away'])
              for m in league if m['season'] == SEASON and m['date'] < t.date()]
    done = {(r['date'], r['home']) for r in logged_rows() if r['kind'] == 'retro'}
    played = [m for m in played if (m[1].isoformat(), m[2]) not in done]
    if not played:
        sys.exit('no unlogged 2026/27 match played before the freeze')
    print(f'{len(played)} matches played before the freeze ({t.date()}), marked retro:')
    write_logged(predict_rows(played, 'retro'), 'retro')

# ---------------------------------------------------------------- scoring
def logged_rows():
    """Rows of every logged prediction file whose content still matches its logged hash."""
    if not LOG.exists():
        return []
    rows = []
    for line in LOG.read_text(encoding='utf-8').splitlines():
        e = json.loads(line)
        path = ROOT / e['file']
        if sha(path) != e['sha256']:
            sys.exit(f"{e['file']} differs from its logged hash; refusing to score it")
        with open(path, encoding='utf-8') as f:
            rows += [dict(r, logged_utc=e['logged_utc']) for r in csv.DictReader(f)]
    return rows

def score():
    import train_simple as ts
    from final_test import paired_bootstrap
    folder = newest()
    results = {(m['date'].isoformat(), m['home'], m['away']): m['ftr'] for m in read_results(folder / '2627_SP1.csv', 'SP1')}
    rep = {'results_file': f'{folder.name}/2627_SP1.csv', 'scored_utc': now_utc().isoformat(timespec='seconds')}
    rows = logged_rows()
    for kind in ('blind', 'retro'):
        sel = [r for r in rows if r['kind'] == kind and (r['date'], r['home'], r['away']) in results
               and (kind == 'retro' or r['logged_utc'] < r['kickoff_utc'])]
        seen, by_variant = set(), {v: [] for v in VARIANTS}
        for r in sorted(sel, key=lambda r: r['logged_utc']):             # the first logged prediction of a match counts
            k = (r['date'], r['home'], r['variant'])
            if k not in seen:
                seen.add(k); by_variant[r['variant']].append(r)
        keys = sorted({(r['date'], r['home'], r['away']) for r in by_variant['B']})
        if not keys:
            rep[kind] = {'n': 0}
            continue
        y = np.array([ts.CLASSES.index(results[k]) for k in keys])
        P, rule = {}, {}
        for v, rs in by_variant.items():
            d = {(r['date'], r['home'], r['away']): r for r in rs}
            P[v] = np.array([[float(d[k][f'p_{c}']) for c in ts.CLASSES] for k in keys])
            rule[v] = np.array([ts.CLASSES.index(d[k]['predicted_draw_rule']) for k in keys])
        nll = {v: -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)) for v, p in P.items()}
        e = {'n': len(keys), 'first': keys[0][0], 'last': keys[-1][0], 'models': {}}
        for v in VARIANTS:
            m = ts.metrics(P[v], y)
            e['models'][v] = {'log_loss': m['log_loss'], 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
                              'draw_rule_accuracy': float((rule[v] == y).mean())}
            if v != 'B':
                e['models'][v]['log_loss_minus_B'] = {k: x for k, x in paired_bootstrap(nll[v] - nll['B']).items() if k != 'p_one_sided'}
        rep[kind] = e
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'forward_score.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
    for kind in ('blind', 'retro'):
        e = rep[kind]
        print(f"\n{kind}: {e['n']} matches" + (f" ({e['first']} to {e['last']})" if e['n'] else ''))
        for v, m in e.get('models', {}).items():
            d = m.get('log_loss_minus_B')
            print(f"  {v:9s} log loss {m['log_loss']:.4f}  accuracy {m['accuracy']:.3f}  macro F1 {m['macro_f1']:.3f}"
                  + (f"  | minus B {d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]" if d else ''))

if __name__ == '__main__':
    import torch
    torch.set_num_threads(4)
    cmds = {'download': download, 'predict': predict_upcoming, 'retro': predict_retro, 'score': score}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    cmds[sys.argv[1]]()
