"""Download extra Football-Data files: earlier La Liga seasons (SP1) and Segunda (SP2) for promoted-team history.

Same audit fields as audit_football_data.py; no model fitting.
"""
from pathlib import Path
import csv, io, json, hashlib, urllib.request
from datetime import datetime
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'raw' / 'football_data_2026-10-26_extra'
OUT.mkdir(parents=True, exist_ok=True)
REQUIRED = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']
JOBS = [(c, 'SP1') for c in ['1213', '1314', '1415', '1516', '1617', '1718', '1819', '1920']] + \
       [(c, 'SP2') for c in ['1213', '1314', '1415', '1516', '1617', '1718', '1819',
                             '1920', '2021', '2122', '2223', '2324', '2425', '2526', '2627']]

def parse_date(s):
    for fmt in ('%d/%m/%Y', '%d/%m/%y'):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(s)

def fetch(job):
    code, div = job
    url = f'https://www.football-data.co.uk/mmz4281/{code}/{div}.csv'
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=25) as response:
            raw = response.read()
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig', errors='replace'))))
        if not rows or not set(REQUIRED).issubset(rows[0]):
            raise ValueError('CSV lacks required fields')
        (OUT / f'{code}_{div}.csv').write_bytes(raw)
        usable = [r for r in rows if all((r.get(k) or '').strip() for k in REQUIRED)]
        dates = [parse_date(r['Date']) for r in usable]
        mismatch = sum(r['FTR'] != ('H' if int(r['FTHG']) > int(r['FTAG']) else 'A' if int(r['FTHG']) < int(r['FTAG']) else 'D')
                       for r in usable)
        keys = [(r['Date'], r['HomeTeam'], r['AwayTeam']) for r in usable]
        return {'season_code': code, 'division': div, 'url': url, 'sha256': hashlib.sha256(raw).hexdigest(),
                'bytes': len(raw), 'rows': len(rows), 'usable_rows': len(usable),
                'missing_required_rows': len(rows) - len(usable), 'date_min': min(dates), 'date_max': max(dates),
                'class_counts': dict(Counter(r['FTR'] for r in usable)),
                'teams': sorted(set(r['HomeTeam'] for r in usable) | set(r['AwayTeam'] for r in usable)),
                'duplicate_match_keys': len(keys) - len(set(keys)), 'score_label_mismatches': mismatch}
    except Exception as e:
        return {'season_code': code, 'division': div, 'url': url, 'error': str(e)}

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(fetch, JOBS))
    report = {'checked_date_local': '2026-10-26', 'purpose': 'source data audit only; no training or test predictions',
              'files': result}
    (OUT / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for r in result:
        print(json.dumps({k: v for k, v in r.items() if k not in ('teams', 'sha256', 'url')}, ensure_ascii=False))
