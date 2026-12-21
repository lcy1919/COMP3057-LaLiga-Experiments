"""Round 3 download: La Liga player availability (2020-2025) and Transfermarkt player-level tables.

Files are written untouched; this script only records URL, bytes and SHA-256 for each one.
"""
from pathlib import Path
import json, hashlib, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
ROUND2 = ROOT / 'data' / 'external' / '2026-10-22_round2'
OUT = ROOT / 'data' / 'external' / '2026-10-26_round3'
AV_COMMIT = '5c6286c24dd58b3c9a6b4f5ccbd0c6e6466cb7dd'
TM_BASE = 'https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/'
SEASONS = ['2020', '2021', '2022', '2023', '2024', '2025']

def fetch(job):
    url, dest = job
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=120) as response:
            raw = response.read()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        return {'url': url, 'file': str(dest.relative_to(ROOT)), 'bytes': len(raw),
                'sha256': hashlib.sha256(raw).hexdigest()}
    except Exception as e:
        return {'url': url, 'file': str(dest.relative_to(ROOT)), 'error': str(e)}

if __name__ == '__main__':
    tree = json.loads((ROUND2 / 'availability_tree.json').read_text(encoding='utf-8'))
    items = tree.get('tree', tree) if isinstance(tree, dict) else tree
    jobs = []
    for i in items:
        p = i.get('path', '') if isinstance(i, dict) else i
        parts = p.split('/')
        if p.startswith('raw/ES1/') and p.endswith('.json') and parts[2] in SEASONS:
            url = f'https://raw.githubusercontent.com/withqwerty/availability-data/{AV_COMMIT}/{p}'
            jobs.append((url, OUT / 'availability' / parts[2] / parts[3]))
    for table in ['appearances', 'game_lineups', 'game_events']:
        jobs.append((TM_BASE + f'{table}.csv.gz', OUT / f'tm_{table}.csv.gz'))
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(fetch, jobs))
    report = {'checked_date_local': '2026-10-26', 'availability_commit': AV_COMMIT,
              'purpose': 'raw download audit only; no features or models', 'files': results}
    (OUT / 'download_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    errors = [r for r in results if 'error' in r]
    print(len(results), 'files,', sum(r.get('bytes', 0) for r in results), 'bytes,', len(errors), 'errors')
    for e in errors:
        print(e)
