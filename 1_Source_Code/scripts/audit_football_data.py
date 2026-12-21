"""Download small official La Liga snapshots and audit without model fitting."""
from pathlib import Path
import csv, io, json, hashlib, urllib.request
from datetime import datetime
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'raw' / 'football_data_2026-10-22'
OUT.mkdir(parents=True, exist_ok=True)
REQUIRED = ['Date','HomeTeam','AwayTeam','FTHG','FTAG','FTR']

def fetch(code):
    url = f'https://www.football-data.co.uk/mmz4281/{code}/SP1.csv'
    try:
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=25) as response:
            raw = response.read()
        text = raw.decode('utf-8-sig', errors='replace')
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows or not set(REQUIRED).issubset(rows[0]):
            raise ValueError('CSV lacks required fields')
        (OUT / f'{code}_SP1.csv').write_bytes(raw)
        usable = [r for r in rows if all(r.get(k,'').strip() for k in REQUIRED)]
        dates = [datetime.strptime(r['Date'], '%d/%m/%Y').date().isoformat() for r in usable]
        mismatch = []
        for i,r in enumerate(usable):
            h,a = int(r['FTHG']),int(r['FTAG'])
            if r['FTR'] != ('H' if h>a else 'A' if h<a else 'D'):
                mismatch.append(i)
        keys = [(r['Date'],r['HomeTeam'],r['AwayTeam']) for r in usable]
        return {'season_code':code,'url':url,'file':str(OUT/f'{code}_SP1.csv'),
                'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),
                'rows':len(rows),'usable_rows':len(usable),'missing_required_rows':len(rows)-len(usable),
                'date_min':min(dates),'date_max':max(dates),'class_counts':dict(Counter(r['FTR'] for r in usable)),
                'teams':len(set(r['HomeTeam'] for r in usable)|set(r['AwayTeam'] for r in usable)),
                'duplicate_match_keys':len(keys)-len(set(keys)), 'score_label_mismatches':len(mismatch),
                'columns':list(rows[0])}
    except Exception as e:
        return {'season_code':code,'url':url,'error':str(e)}

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(fetch,['2021','2122','2223','2324','2425','2526','2627']))
    report = {'checked_date_local':'2026-10-22','purpose':'source data audit only; no training or test predictions', 'seasons':result}
    (OUT/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    for row in result:
        print(json.dumps({k:v for k,v in row.items() if k not in ['columns','file','sha256']},ensure_ascii=False))
