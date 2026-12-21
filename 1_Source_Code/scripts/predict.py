"""Predict one match: give a home team, an away team and a date, get home-win / draw / away-win probabilities and
the predicted result (basic functionality 2 of the topic guide).

  predict.py "Real Madrid" "Barcelona" 2024-10-26                  the complete system B+M1+M2 (a played fixture)
  predict.py "Real Madrid" "Barcelona" 2024-10-26 --variant all    B, B+M1, B+M2 and B+M1+M2 side by side
  predict.py "Girona" "Betis" 2025-01-08 --variant B --json        any pair on any date: a fixture that was never played

What happens:
1. Pre-match records. Both teams' records are built from results on strictly earlier dates only (build_features.Form,
   the code that made the training features): points, goals for and against over the last five matches and over the
   last five at the same venue, Segunda share, promoted flag. Team names are those of football-data.co.uk.
2. Pre-match context for M1 (rest days, matches in the last 7/14 days, previous competition). It comes from the
   annotated calendar (context_v2.csv) when the fixture is in it; for any other fixture the calendar is unknown, the
   coverage mask is 0 and the M1 gate falls back to the basic network.
3. Model. The 5-seed ensemble trained for that season exactly as in the walk-forward protocol: fit 2013/14 up to two
   seasons before, early-stop on the season before. For 2025/26 and later this is the final system (fit to 2023/24,
   early-stop on 2024/25). Weights are trained on first use and cached under data/results/predict_models/.
4. Decision. The class with the highest probability, and the class under the draw rule argmax(log P + delta [D]),
   with the delta chosen on earlier walk-forward seasons only (the final delta from 2025/26 on).
   Variants with the M2 head also return expected goals and the most likely scores.

Until the test season has been scored once (final_test.py --final), dates from 2025/26 on are refused, so that no
2025/26 result or prediction is looked at early.
"""
from pathlib import Path
from datetime import date
import difflib, json, sys
import numpy as np
import torch
import oos, models, fitting, train_m1 as m1, train_simple as ts, pilot_check as pc
import build_features as bf
import final_test as F
from draw_threshold import best_delta, decide
from walk_forward import FOLDS

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'data' / 'results' / 'predict_models'
VARIANTS = ['B', 'B+M1', 'B+M2', 'B+M1+M2']
CONTEXT_FIELDS = ['rest_days', 'n7', 'n14', 'prev_comp', 'sched_ok', 'league_rest_days', 'susp_w', 'susp_ok', 'inj_w',
                  'inj_ok', 'susp_dev', 'susp_dev_ok', 'inj_dev', 'inj_dev_ok']

def season_of(d):
    """Season code of a date; a season runs from July to June ('2425' = 2024/25)."""
    y = d.year if d.month >= 7 else d.year - 1
    return f'{y % 100:02d}{(y + 1) % 100:02d}'

def test_scored():
    return (ROOT / 'data' / 'results' / 'final' / 'main_test.json').exists()

def check_date(d):
    season = season_of(d)
    if season not in pc.SEASONS or pc.SEASONS.index(season) < pc.SEASONS.index(FOLDS[0]):
        sys.exit(f'{d}: dates from 2016/17 to 2026/27 are supported (earlier seasons have too little training data)')
    if not F.allowed(season, FOLDS[-1]) and not test_scored():
        sys.exit(f'{d} is in or after the held-out test season 2025/26, which has not been scored yet '
                 '(final_test.py --final); until then use a date up to the end of 2024/25')
    return season

_RESULTS = {}
def results_before(d):
    """La Liga and Segunda results on strictly earlier dates, in date order."""
    if not _RESULTS:
        _RESULTS['league'] = pc.load('SP1')
        _RESULTS['all'] = sorted(_RESULTS['league'] + pc.load('SP2'), key=lambda m: m['date'])
    return [m for m in _RESULTS['all'] if m['date'] < d]

def records(home, away, d, season):
    """The 16 pre-match feature values of the fixture and a readable summary of each team's last five matches."""
    earlier = results_before(d)
    form = bf.Form(_RESULTS['league'])                  # La Liga membership per season, from the fixture lists
    for m in earlier:
        form.add(m)
    for team in (home, away):
        if team not in form.history:
            close = difflib.get_close_matches(team, sorted(form.history), n=5, cutoff=0.4)
            sys.exit(f'unknown team "{team}" (no La Liga or Segunda result before {d}). Did you mean: {", ".join(close) or "?"}')
    show = lambda team: [{'date': x[0].isoformat(), 'points': x[1], 'goals_for': x[2], 'goals_against': x[3], 'division': x[4]}
                         for x in form.last(team, d)]
    return form.row(home, away, d, season), {'home_last5': show(home), 'away_last5': show(away)}

_CALENDAR = {}
def context_for(key, away):
    """The fixture's annotated pre-match context, or an empty one (every coverage mask 0) if it is not in the calendar."""
    if not _CALENDAR:
        _CALENDAR.update(m1.read_context())
    row = _CALENDAR.get(key)
    if row is not None and row['away'] == away:
        return row, True
    return {p + f: ('0' if f.endswith('_ok') or f in ('n7', 'n14') else '') for p in ('h_', 'a_') for f in CONTEXT_FIELDS}, False

def delta_for(variant, season):
    """Draw-rule delta: chosen on the walk-forward seasons before `season`; the final delta from 2025/26 on."""
    r = oos.run(F.tuned()[variant], verbose=False)
    p, y, fold = r['probs'].mean(0), r['y'], r['fold']
    if season in FOLDS:
        prev = fold < FOLDS.index(season)
        return best_delta(p[prev], y[prev])[0] if prev.any() else 0.0
    if F.FROZEN.exists():
        return json.loads(F.FROZEN.read_text(encoding='utf-8'))['final_delta'][variant]
    return best_delta(p, y)[0]

def ensemble(variant, model_season, spec, xs, cs, ys, goals):
    """The five trained models of a variant for a season; trained once, then loaded from the weight cache."""
    path = WEIGHTS / f"{variant.replace('+', '_')}_{model_season}_{oos.fingerprint(F.tuned()[variant])}.pt"
    if path.exists():
        nets = []
        for state in torch.load(path, weights_only=True):
            net = models.Model(spec['kind'], xs['fit'].shape[1], m1.FIELDS_PER_SIDE, m1.MASK_COLS, head=spec['head'],
                               dropout=spec['dropout'], hidden=spec['hidden'])
            net.load_state_dict(state)
            nets.append(net.eval())
        return nets
    print(f'  training {variant} for season {model_season} (5 seeds, cached afterwards) ...', file=sys.stderr, flush=True)
    nets = fitting.fit_seeds(spec, xs, cs, ys, goals, keep_models=True)[2]
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save([n.state_dict() for n in nets], path)
    return nets

def predict_match(home, away, when, variant='B+M1+M2'):
    """Probabilities and predicted result of one fixture; see the module docstring. `when` is a date or 'YYYY-MM-DD'."""
    d = when if isinstance(when, date) else date.fromisoformat(when)
    season = check_date(d)
    model_season = season if F.allowed(season, F.TEST) else F.TEST         # 2026/27 uses the final system
    feats, last5 = records(home, away, d, season)
    key = (season, d.isoformat(), home)
    query = {'season': season, 'split': 'query', 'date': d.isoformat(), 'home': home, 'away': away,
             'ftr': 'H', 'fthg': 0, 'ftag': 0, **feats}                    # label and score are placeholders, never used
    ctx = F.context(m1.CTX, pc.SEASONS[pc.SEASONS.index(model_season) - 1])     # fit and early-stop seasons only
    ctx[key], in_calendar = context_for(key, away)
    spec = oos.full_spec(F.tuned()[variant])
    xs, cs, ys, goals = fitting.inputs(F.split(model_season, val_rows=[query]), ctx, spec)
    nets = ensemble(variant, model_season, spec, xs, cs, ys, goals)
    x, c = torch.tensor(xs['val']), torch.tensor(cs['val'])
    probs, grids, lams, gates = [], [], [], []
    with torch.no_grad():
        for net in nets:
            out, gate = net(x, c, return_gate=True)
            probs.append(net.class_probs(out)[0].numpy())
            if spec['head'] != 'softmax':
                grids.append(net.grid(out)[0].numpy()); lams.append([float(out[0]), float(out[1])])
            if gate is not None:
                gates.append(float(gate.mean()))
    p = np.mean(probs, 0)
    delta = delta_for(variant, season)
    res = {'home': home, 'away': away, 'date': d.isoformat(), 'season': season, 'variant': variant,
           'model': f'5-seed ensemble, early-stopped on {pc.SEASONS[pc.SEASONS.index(model_season) - 1]}',
           'probabilities': {k: round(float(v), 4) for k, v in zip(ts.CLASSES, p)},
           'predicted': ts.CLASSES[int(p.argmax())],
           'predicted_with_draw_rule': ts.CLASSES[int(decide(p[None], delta)[0])], 'delta': delta,
           'records': {k: round(v, 3) for k, v in feats.items()}, **last5,
           'calendar_context_available': in_calendar}
    if gates:
        res['m1_gate_mean'] = round(float(np.mean(gates)), 4) if in_calendar else 0.0
        res['m1_note'] = ('context from the annotated calendar' if in_calendar else
                          'fixture not in the calendar: coverage mask 0, so the gate adds nothing and the trunk alone predicts')
    if grids:
        g = np.mean(grids, 0)
        top = np.dstack(np.unravel_index(np.argsort(g, axis=None)[::-1][:5], g.shape))[0]
        res['expected_goals'] = [round(float(v), 2) for v in np.mean(lams, 0)]
        res['most_likely_scores'] = [{'score': f'{i}-{j}', 'p': round(float(g[i, j]), 4)} for i, j in top]
        res['score_grid'] = np.round(g[:6, :6], 4).tolist()                 # P(home goals i, away goals j), 0..5
    played = [m for m in _RESULTS['all'] if m['date'] == d and m['home'] == home and m['away'] == away]
    if played:                                                              # only reachable for dates check_date allows
        res['actual'] = f"{played[0]['ftr']} ({played[0]['hg']}-{played[0]['ag']})"
    return res

E_STAR = 'E*'

def e_star_sources(season):
    """(ordered (date, home, away) keys, {component: (n, 3) probabilities}, draw delta) of E* for one season.
    2016/17-2024/25: the walk-forward reference run (each season predicted by models that never saw it); 2025/26: the
    scored test predictions (after final_test.py --plan-e)."""
    import plan_e, comparators as C
    if season in FOLDS:
        rows = [r for r in ts.read_rows() if r['season'] in FOLDS]
        rows = [r for v in FOLDS for r in rows if r['season'] == v]                  # oos order: fold by fold
        n, dc = plan_e.reference_probs().mean(0), C.load_cached(f"dc_rolling_xi{F.selected()['dc_xi']}").mean(0)
        e = F.e_star(n, dc)
        r = oos.run(F.tuned()['B'], verbose=False)
        assert [ts.CLASSES.index(x['ftr']) for x in rows] == r['y'].tolist()
        prev = r['fold'] < FOLDS.index(season)
        delta = best_delta(e[prev], r['y'][prev])[0] if prev.any() else 0.0
        sel = [i for i, x in enumerate(rows) if x['season'] == season]
        return ([(rows[i]['date'], rows[i]['home'], rows[i]['away']) for i in sel],
                {E_STAR: e[sel], F.N_NAME: n[sel], F.DC_ROLL: dc[sel]}, delta)
    done = ROOT / 'data' / 'results' / 'final' / 'plan_e_test_predictions.npz'
    if season == F.TEST and done.exists():
        z = np.load(done)
        keys = [(x['date'], x['home'], x['away']) for x in F.split(F.TEST)['val']]
        return keys, {k: z[k] for k in (E_STAR, F.N_NAME, F.DC_ROLL)}, json.loads(F.FROZEN.read_text(encoding='utf-8'))['final_delta'][E_STAR]
    sys.exit('E* needs the announced starting line-up, so it predicts played La Liga fixtures of 2016/17-2024/25 '
             '(and 2025/26 once final_test.py --plan-e has run); use a B variant for other fixtures')

def predict_e_star(home, away, when):
    """E* (addenda 4-5) for a played fixture: 0.5 x N (form + Elo + line-up values by position + four more leagues,
    M2 head) + 0.5 x Dixon-Coles updated during the season, from predictions made without that season's data."""
    import plan_e, extra_data as X
    d = when if isinstance(when, date) else date.fromisoformat(when)
    season = check_date(d)
    keys, comp, delta = e_star_sources(season)
    if (d.isoformat(), home, away) not in keys:
        sys.exit(f'{home} v {away} on {d} is not a played La Liga fixture of {season} (E* needs its line-up)')
    i = keys.index((d.isoformat(), home, away))
    p = comp[E_STAR][i]
    res = {'home': home, 'away': away, 'date': d.isoformat(), 'season': season, 'variant': E_STAR,
           'model': f'0.5 N + 0.5 Dixon-Coles (rolling); fitted without {season}',
           'probabilities': {k: round(float(v), 4) for k, v in zip(ts.CLASSES, p)},
           'predicted': ts.CLASSES[int(p.argmax())], 'predicted_with_draw_rule': ts.CLASSES[int(decide(p[None], delta)[0])],
           'delta': delta, 'components': {k: {c: round(float(v), 4) for c, v in zip(ts.CLASSES, q[i])} for k, q in comp.items() if k != E_STAR}}
    Ft = plan_e.features(max(season, plan_e.LAST, key=pc.SEASONS.index))
    j = [n for n, (c, dd, h) in enumerate(zip(Ft['code'], Ft['date'], Ft['home'])) if c == 'SP1' and dd == d.isoformat() and h == home]
    if j:                                                          # line-up market values known before kickoff
        v = Ft['values'][j[0]]
        res['lineup_value_eur_m'] = {side: {'starting_xi': None if np.isnan(v[o]) else round(float(np.expm1(v[o])), 1),
                                            'squad_regulars': None if np.isnan(v[o + 1]) else round(float(np.expm1(v[o + 1])), 1)}
                                     for side, o in (('home', 0), ('away', len(X.VALUE_FIELDS)))}
    results_before(d)
    played = [m for m in _RESULTS['all'] if m['date'] == d and m['home'] == home and m['away'] == away]
    if played:
        res['actual'] = f"{played[0]['ftr']} ({played[0]['hg']}-{played[0]['ag']})"
    return res

def show(res):
    p = res['probabilities']
    print(f"\n{res['home']} v {res['away']}, {res['date']}  [{res['variant']}; {res['model']}]")
    print(f"  P(home win) {p['H']:.3f}   P(draw) {p['D']:.3f}   P(away win) {p['A']:.3f}")
    print(f"  predicted: {res['predicted']} (highest probability)   {res['predicted_with_draw_rule']} (draw rule, delta {res['delta']})"
          + (f"   actual: {res['actual']}" if 'actual' in res else ''))
    if 'expected_goals' in res:
        print(f"  expected goals {res['expected_goals'][0]} - {res['expected_goals'][1]};  most likely scores: "
              + ', '.join(f"{s['score']} ({s['p']:.3f})" for s in res['most_likely_scores'][:3]))
    if 'm1_note' in res:
        print(f"  M1: {res['m1_note']}" + (f", mean gate {res['m1_gate_mean']}" if res['calendar_context_available'] else ''))
    for k, q in res.get('components', {}).items():
        print(f"  component {k}: H {q['H']:.3f}  D {q['D']:.3f}  A {q['A']:.3f}")
    if 'lineup_value_eur_m' in res:
        h, a = res['lineup_value_eur_m']['home'], res['lineup_value_eur_m']['away']
        print(f"  starting XI market value (EUR m, valued before the match): {res['home']} {h['starting_xi']}, {res['away']} {a['starting_xi']}")

def show_records(res):
    r = res['records']
    print('\npre-match records (per-match averages over the last five; earlier dates only):')
    for side, key, venue in (('home', 'h', 'home'), ('away', 'a', 'away')):
        last = ' '.join(f"{x['goals_for']}-{x['goals_against']}" for x in res[f'{side}_last5'])
        print(f"  {res[side]:14s} points {r[key + '_pts5']:.1f}  scored {r[key + '_gf5']:.1f}  conceded {r[key + '_ga5']:.1f}  | "
              f"last five {venue}: points {r[f'{key}_{venue}_pts5']:.1f}  scored {r[f'{key}_{venue}_gf5']:.1f}  "
              f"conceded {r[f'{key}_{venue}_ga5']:.1f}  | promoted {int(r[key + '_promoted'])}  | last five scores: {last}")

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Predict one La Liga match from pre-match records.',
                                 epilog='See the module docstring for what each step does.')
    ap.add_argument('home'); ap.add_argument('away'); ap.add_argument('date', help='YYYY-MM-DD')
    ap.add_argument('--variant', default='B+M1+M2', choices=VARIANTS + [E_STAR, 'all'],
                    help="E* = the final recommended system, for played fixtures only (it needs the line-up)")
    ap.add_argument('--json', action='store_true', help='print the full result as JSON')
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.variant == E_STAR:
        out = [predict_e_star(a.home, a.away, a.date)]
        records(a.home, a.away, date.fromisoformat(a.date), out[0]['season'])
    else:
        out = [predict_match(a.home, a.away, a.date, v) for v in (VARIANTS if a.variant == 'all' else [a.variant])]
    if a.variant == E_STAR and not a.json:
        show(out[0])
        sys.exit()
    if a.json:
        print(json.dumps(out if a.variant == 'all' else out[0], ensure_ascii=False, indent=1))
    else:
        show_records(out[0])
        for res in out:
            show(res)
