"""Quick check: do fixture-load and absence inputs add information beyond the 16 form features?

Plain concatenation (not the gated M1 design) on the training seasons that have schedule data, early-stop on
pilot_check.EARLY_STOP_SEASON and evaluate VAL_SEASON. 2025/26 and 2026/27 are never loaded.
"""
from pathlib import Path
import csv, json
import numpy as np
import train_simple as ts
from pilot_check import TRAIN_SEASONS, EARLY_STOP_SEASON, VAL_SEASON

ROOT = Path(__file__).resolve().parents[1]
SCHED = ROOT / 'data' / 'external' / '2026-10-22_round2' / 'laliga_external_schedule_pilot.csv'
ABS = ROOT / 'data' / 'external' / '2026-10-26_round3' / 'absence_features.csv'
OUT = ROOT / 'data' / 'results' / 'context_increment_val_2026-10-26.json'
EURO = {'CL', 'EL', 'UCOL', 'CLQ', 'ELQ', 'ECLQ', 'USC'}

def context_rows():
    absence = {r['tm_game_id']: r for r in csv.DictReader(open(ABS, encoding='utf-8'))}
    ctx = {}
    for r in csv.DictReader(open(SCHED, encoding='utf-8-sig')):     # build_external_pilot.py writes a BOM
        a = absence.get(r['tm_game_id'], {})
        vals = []
        for side in ('home', 'away'):
            gap = r[side + '_recorded_calendar_gap_days']
            vals += [min(int(gap), 14) if gap else 14,
                     float(r[side + '_recorded_matches_previous_14d'] or 0),
                     float(r[side + '_previous_recorded_competition'] in EURO),
                     float(a.get(side + '_injured_weight', 0)) + float(a.get(side + '_suspended_weight', 0))]
        ctx[(r['season_code'], r['date'], r['home'])] = vals
    return ctx

def main():
    ctx = context_rows()
    key = lambda r: (r['season'], r['date'], r['home'])
    rows = [r for r in ts.read_rows() if key(r) in ctx]
    parts = {'fit': [r for r in rows if r['season'] in TRAIN_SEASONS and r['season'] != EARLY_STOP_SEASON],
             'stop': [r for r in rows if r['season'] == EARLY_STOP_SEASON],
             'val': [r for r in rows if r['season'] == VAL_SEASON]}
    report = {'checked_date_local': '2026-10-26', 'rows': {k: len(v) for k, v in parts.items()},
              'fit_seasons': sorted({r['season'] for r in parts['fit']}),
              'protocol': 'fit = training seasons with schedule data, early stop and evaluate as in train_simple; 5 seeds; argmax'}
    for name, use_ctx in (('form_only', False), ('form_plus_context', True)):
        xs, ys = ts.make_matrices(parts, extra=(lambda r: ctx[key(r)]) if use_ctx else None)
        report[name] = {}
        for kind in ('logreg', 'mlp'):
            runs = [ts.metrics(ts.train(kind, s, xs, ys, in_dim=xs['fit'].shape[1])[0], ys['val']) for s in ts.SEEDS]
            report[name][kind] = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))]
                                  for k in ('accuracy', 'macro_f1', 'log_loss', 'brier')}
            print(name, kind, {k: [round(v, 4) for v in s] for k, s in report[name][kind].items()})
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('rows', report['rows'], report['fit_seasons'])

if __name__ == '__main__':
    main()
