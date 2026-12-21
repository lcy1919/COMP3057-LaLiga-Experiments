"""Audit joins and build date-only schedule proxies, never model predictions."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import date,datetime
from bisect import bisect_left
import csv,gzip,io,json,unicodedata,hashlib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data'/'external'/'2026-10-22_round2'
def table(name):
    return list(csv.DictReader(io.StringIO(gzip.decompress((OUT/f'tm_{name}.csv.gz').read_bytes()).decode('utf-8-sig'))))
def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c)).lower()
ALIASES={
 'Alaves':'Deportivo Alavés','Almeria':'UD Almería','Ath Bilbao':'Athletic Bilbao',
 'Ath Madrid':'Atlético de Madrid','Barcelona':'FC Barcelona','Betis':'Real Betis Balompié',
 'Cadiz':'Cádiz CF','Celta':'Celta de Vigo','Elche':'Elche CF','Espanol':'RCD Espanyol Barcelona',
 'Getafe':'Getafe CF','Girona':'Girona FC','Granada':'Granada CF','Las Palmas':'UD Las Palmas',
 'Leganes':'CD Leganés','Levante':'Levante UD','Mallorca':'RCD Mallorca','Osasuna':'CA Osasuna',
 'Oviedo':'Real Oviedo','Real Madrid':'Real Madrid','Sevilla':'Sevilla FC','Sociedad':'Real Sociedad',
 'Valencia':'Valencia CF','Valladolid':'Real Valladolid CF','Vallecano':'Rayo Vallecano','Villarreal':'Villarreal CF'}

if __name__=='__main__':
    games=table('games'); clubs=table('clubs'); comps=table('competitions')
    ids={norm(r['name']):r['club_id'] for r in clubs}
    alias_ids={k:ids[norm(v)] for k,v in ALIASES.items()}
    (OUT/'team_alias_map.json').write_text(json.dumps({k:{'tm_name':ALIASES[k],'tm_id':v} for k,v in alias_ids.items()},ensure_ascii=False,indent=2),encoding='utf-8')
    relevant=set(alias_ids.values())
    calendar=defaultdict(list)
    for g in games:
        if not g['date'] or not g['home_club_goals'] or not g['away_club_goals']:
            continue
        for side in ['home','away']:
            team=g[side+'_club_id']
            if team in relevant:
                calendar[team].append((date.fromisoformat(g['date']),g))
    for entries in calendar.values(): entries.sort(key=lambda x:(x[0],x[1]['game_id']))
    es=[g for g in games if g['competition_id']=='ES1']
    index=defaultdict(list)
    for g in es: index[(g['date'],g['home_club_id'],g['away_club_id'])].append(g)
    result=[]; issues=[]; examples=[]; byseason=Counter(); stadiums=defaultdict(set)
    calendar_comp=Counter(g['competition_id'] for g in games if g['home_club_id'] in relevant or g['away_club_id'] in relevant)
    for code in ['2122','2223','2324','2425','2526']:
        rows=list(csv.DictReader((ROOT/'data'/'raw'/'football_data_2026-10-22'/f'{code}_SP1.csv').open(encoding='utf-8-sig',newline='')))
        for r in rows:
            d=datetime.strptime(r['Date'],'%d/%m/%Y').date(); h=alias_ids[r['HomeTeam']]; a=alias_ids[r['AwayTeam']]
            matches=index[(d.isoformat(),h,a)]
            if len(matches)!=1:
                issues.append({'season':code,'date':d.isoformat(),'home':r['HomeTeam'],'away':r['AwayTeam'],'matches':len(matches)});continue
            g=matches[0]
            if (int(g['home_club_goals']),int(g['away_club_goals']))!=(int(r['FTHG']),int(r['FTAG'])):
                issues.append({'game_id':g['game_id'],'issue':'score mismatch'});continue
            byseason[code]+=1
            stadiums[(code,r['HomeTeam'])].add(g['stadium'])
            row={'season_code':code,'date':d.isoformat(),'home':r['HomeTeam'],'away':r['AwayTeam'],'tm_game_id':g['game_id'],
                 'stadium_retro_record':g['stadium']}
            for side,team in [('home',h),('away',a)]:
                entries=calendar[team]; dates=[x[0] for x in entries]; i=bisect_left(dates,d)
                prior=entries[:i]
                leagues=[x for x in prior if x[1]['competition_id']=='ES1']
                prev=prior[-1] if prior else None; leagueprev=leagues[-1] if leagues else None
                row[side+'_recorded_calendar_gap_days']=(d-prev[0]).days if prev else ''
                # A long gap can mean off-season or missing lower-tier fixtures, not rest.
                gap=(d-prev[0]).days if prev else None
                row[side+'_gap_within_30d']=int(gap is not None and gap<=30)
                row[side+'_usable_recent_gap_days']=gap if gap is not None and gap<=30 else ''
                row[side+'_calendar_completeness_verified']=0
                row[side+'_previous_recorded_competition']=prev[1]['competition_id'] if prev else ''
                row[side+'_laliga_gap_days']=(d-leagueprev[0]).days if leagueprev else ''
                for n in [7,14]: row[f'{side}_recorded_matches_previous_{n}d']=sum(0<(d-p[0]).days<=n for p in prior)
                if prev and leagueprev and prev[0]>leagueprev[0] and (d-prev[0]).days<=30 and (d-leagueprev[0]).days<=30 and len(examples)<12:
                    examples.append({'target_date':d.isoformat(),'team':r['HomeTeam'] if side=='home' else r['AwayTeam'],
                                     'previous_recorded_date':prev[0].isoformat(),'previous_competition':prev[1]['competition_id'],
                                     'calendar_gap_days':(d-prev[0]).days,'laliga_gap_days':(d-leagueprev[0]).days})
            result.append(row)
    if result:
        with (OUT/'laliga_external_schedule_pilot.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    panel=list(csv.DictReader((OUT/'availability_panel.csv').open(encoding='utf-8-sig')))
    status={}
    for name in ['athletic-bilbao.json','atletico-madrid.json']:
        obj=json.loads((OUT/name).read_text(encoding='utf-8'))
        counters=Counter(m['status'] for c in obj['competitions'] for p in c['players'] for m in p['matches'])
        status[name]={'scrapedAt':obj['scrapedAt'],'competitions':[c['code'] for c in obj['competitions']], 'player_match_status_counts':dict(counters)}
    weather={}
    for p in OUT.glob('weather*.json'):
        if p.name.endswith('_audit.json'):
            continue
        obj=json.loads(p.read_text(encoding='utf-8'));weather[p.name]={k:{'n':len(v),'non_null':sum(x is not None for x in v)} for k,v in obj['hourly'].items() if k!='time'}
    audit={'date':'2026-10-22','games_rows':len(games),'games_date_max':max(g['date'] for g in games),'laliga_season_counts':dict(sorted(Counter(g['season'] for g in es).items())),
           'matched_by_season':dict(byseason),'joined_rows':len(result),'join_issues':issues,
           'calendar_competitions':dict(calendar_comp),'comp_names':{c['competition_id']:c['name'] for c in comps if c['competition_id'] in calendar_comp},
           'gap_examples':examples,'stadium_missing':sum(not x['stadium_retro_record'] for x in result),
           'stadium_variations':[{'season':k[0],'team':k[1],'stadiums':sorted(v)} for k,v in stadiums.items() if len(v)>1],
           'availability_spanish_club_season_counts':dict(sorted(Counter(r['season'] for r in panel if r['league']=='ES1').items())),
           'availability_samples':status,'weather':weather,
           'limitations':['calendar is source-recorded competitive fixtures, not verified complete all-match exposure',
                          'date-only gaps are not exact rest hours or match-completion intervals',
                          'stadium is retrospective and pre-match announcement time has not been verified',
                          'absence data scraped retrospectively and season summaries leak future information',
                          'weather samples are Madrid city, not stadium-matched fixtures']}
    (OUT/'external_join_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:audit[k] for k in ['games_rows','games_date_max','matched_by_season','joined_rows','join_issues','gap_examples','stadium_missing','stadium_variations','availability_spanish_club_season_counts','weather']},ensure_ascii=True,indent=2))
