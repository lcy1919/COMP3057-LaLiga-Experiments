"""Acquire and inspect external football pilots; does not train any model."""
from pathlib import Path
import urllib.request, urllib.parse, json, hashlib, csv, io, gzip, sys
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data'/'external'/'2026-10-22_round2'
OUT.mkdir(parents=True,exist_ok=True)
HEADERS={'User-Agent':'COMP3057-source-audit/1.0'}

def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers=HEADERS),timeout=35) as r:
        data=r.read(60_000_001)
    if len(data)>60_000_000:
        raise ValueError('Pilot download exceeds 60MB cap')
    return data

def acquire(item):
    name,url=item
    try:
        data=get(url)
        p=OUT/name
        if p.exists() and p.read_bytes()!=data:
            raise ValueError('Snapshot already exists with different bytes; use a new version directory')
        p.write_bytes(data)
        report={'name':name,'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
        if name.endswith('.csv.gz') or name.endswith('.csv'):
            content=gzip.decompress(data) if name.endswith('.gz') else data
            rows=list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
            report.update(rows=len(rows),columns=list(rows[0]) if rows else [],first_row=rows[0] if rows else {})
        elif name.endswith('.json'):
            obj=json.loads(data)
            report['json_type']=type(obj).__name__
            report['keys']=list(obj)[:25] if isinstance(obj,dict) else []
        return report
    except Exception as e:
        return {'name':name,'url':url,'error':str(e)}

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    items=[]
    for repo,alias in [('dcaribou/transfermarkt-datasets','transfermarkt'),('withqwerty/availability-data','availability')]:
        meta=json.loads(get(f'https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1'))
        (OUT/f'{alias}_tree.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        sha=meta['sha']
        items.append((f'{alias}_README.md',f'https://raw.githubusercontent.com/{repo}/{sha}/README.md'))
        if alias=='availability':
            selected=[x['path'] for x in meta['tree'] if x['path'].startswith('raw/ES1/2024/') and x['path'].endswith('.json')]
            selected=sorted(selected)
            for path in selected[:2]:
                items.append((Path(path).name,f'https://raw.githubusercontent.com/{repo}/{sha}/{path}'))
            items.append(('availability_panel.csv',f'https://raw.githubusercontent.com/{repo}/{sha}/cleaned/panel.csv'))
            print('Availability 2024/25 ES1 club files:',len(selected))
    host='https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/'
    for table in ['games','clubs','competitions']:
        items.append((f'tm_{table}.csv.gz',host+table+'.csv.gz'))
    for year in ['2021','2025']:
        params={'latitude':40.4168,'longitude':-3.7038,'start_date':year+'-08-15','end_date':year+'-08-15',
                'hourly':'temperature_2m_previous_day1','models':'gfs_seamless','timezone':'UTC'}
        items.append((f'weather_previous_day1_madrid_city_{year}.json','https://previous-runs-api.open-meteo.com/v1/forecast?'+urllib.parse.urlencode(params)))
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports=list(pool.map(acquire,items))
    (OUT/'download_audit.json').write_text(json.dumps({'checked_date':'2026-10-22','sources':reports},ensure_ascii=False,indent=2),encoding='utf-8')
    for r in reports:
        print(json.dumps(r,ensure_ascii=False)[:3200])
