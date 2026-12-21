"""Validation of M1 (walk-forward 2016/17-2024/25 only; 2025/26 and 2026/27 never loaded).

1  What does M1 learn? All variants use the tuned B+M1 hyperparameters (configs/tuned_specs.json) and are compared
   with the tuned B on the same folds and seeds.
     load_only      rest days, matches in 7/14 days, league rest   (competition type zeroed)
     comp_only      previous competition type only                 (load zeroed)
     placebo_next   every schedule field taken from the NEXT fixture instead of the previous one. It is still
                    pre-match information (fixture lists are public; the next fixture is always decided by games
                    already played), but it cannot carry fatigue from the past.
     elo_only       a team-strength control: pre-match Elo (from earlier results only) in the encoder, no schedule
     m1_plus_elo    schedule + Elo: does the schedule add anything once strength is given?
   Diagnostic context files are written to data/processed/ (context_v2_placebo_next.csv, context_v2_elo.csv).
   Elo (scripts/elo.py) occupies the two absence slots (susp_w = Elo/100, susp_ok = 1; inj slots empty).
2  Does the gate fall back to B? The tuned B+M1 is retrained per fold and seed and predicts the validation season
   twice: with its context, and with the context unobserved (sched_ok = 0, as in 2026/27). With no context the gate
   path is exactly zero, so the prediction is the trunk alone; it should be close to the tuned B.
"""
from pathlib import Path
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
import numpy as np
import torch
import train_simple as ts
import train_m1 as m1
import models
import oos
import elo as E
from elo import read_v2, write_ctx
from walk_forward import FOLDS
from walk_forward_m1 import cluster_ci, fold_t_ci, NLL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'results' / 'validate_m1_2026-11-03.json'
PLACEBO = oos.CONTEXTS['placebo_next']

def tuned_specs():
    t = json.loads((ROOT / 'configs' / 'tuned_specs.json').read_text(encoding='utf-8'))
    return t['B'], t['B+M1']

def build_placebo():
    """Same calendar as annotate_context (Transfermarkt non-league + Football-Data SP1/SP2), looking forward."""
    import annotate_context as ac
    from datetime import date
    src = ac.load_sources()
    fd_league = defaultdict(list)
    for m in src['league'] + src['tier2']:
        for t in (m['home'], m['away']):
            fd_league[t].append(m['date'])
    for v in fd_league.values():
        v.sort()
    calendar = {t: sorted(src['other'].get(club, []) + [(d, 'league') for d in fd_league[t]])
                for t, club in src['name_map'].items()}
    rows, fields = read_v2()
    for r in rows:
        d = date.fromisoformat(r['date'])
        for p, team in (('h_', r['home']), ('a_', r['away'])):
            ld = fd_league[team]
            j = bisect_right(ld, d)
            r[p + 'league_rest_days'] = (ld[j] - d).days if j < len(ld) else ''
            cal = calendar.get(team)
            if cal is not None and d <= src['tm_end']:
                nxt = cal[bisect_right(cal, (d, '￿')):]               # strictly later fixtures
                r[p + 'rest_days'] = (nxt[0][0] - d).days if nxt else ''
                r[p + 'prev_comp'] = nxt[0][1] if nxt else ''
                r[p + 'n7'] = sum((e[0] - d).days <= 7 for e in nxt[:10]) if nxt else ''
                r[p + 'n14'] = sum((e[0] - d).days <= 14 for e in nxt[:10]) if nxt else ''
                r[p + 'sched_ok'] = int(bool(nxt))
            else:
                for k in ('rest_days', 'prev_comp', 'n7', 'n14'):
                    r[p + k] = ''
                r[p + 'sched_ok'] = 0
    write_ctx(PLACEBO, rows, fields)

def gate_fallback(spec_m1, spec_b):
    """Retrain tuned B+M1 per fold/seed; predict with and without context (sched_ok = 0)."""
    s = oos.full_spec(spec_m1)
    with_ctx, without_ctx, gates = [], [], []
    for v in FOLDS:
        xs, cs, ys, _, _ = oos.fold_data(v, s['absence'], s['context'])
        c = m1.drop(cs, oos.drop_columns(s['drop']))
        masked = c['val'].copy()
        sched = m1.SCHEDULE + [m1.CTX_NAMES.index('log_league_rest')]
        for side in (0, m1.FIELDS_PER_SIDE):
            masked[:, [side + i for i in sched]] = 0
            masked[:, side + m1.CTX_NAMES.index('prev_none')] = 1                 # as written for 2026/27
        pw, pn, gs = [], [], []
        for seed in ts.SEEDS:
            torch.manual_seed(seed)
            model = m1.Model(s['kind'], s['head'], dropout=s['dropout'], hidden=s['hidden'])
            model = models.train(model, seed, xs, c, ys, None, lr=s['lr'], weight_decay=s['weight_decay'])[0]
            pw.append(models.predict(model, xs['val'], c['val'])[0])
            pn.append(models.predict(model, xs['val'], masked)[0])
            with torch.no_grad():
                gs.append(float(model.hidden(torch.tensor(xs['val']), torch.tensor(c['val']))[1].mean()))
        with_ctx.append(np.stack(pw)); without_ctx.append(np.stack(pn)); gates.append(gs)
    return np.concatenate(with_ctx, axis=1), np.concatenate(without_ctx, axis=1), gates

def main():
    build_placebo()
    elo = E.build_elo()
    spec_b, spec_m1 = tuned_specs()
    base = {k: v for k, v in spec_m1.items() if k != 'drop'}
    variants = {'B': spec_b, 'B+M1': spec_m1,
                'load_only': {**base, 'drop': 'absence+comp'},
                'comp_only': {**base, 'drop': 'absence+load'},
                'placebo_next': {**spec_m1, 'context': 'placebo_next'},
                'elo_only': {**base, 'context': 'elo', 'drop': 'schedule+load'},
                'm1_plus_elo': {**base, 'context': 'elo'}}
    res = {n: E.run(s, verbose=False) for n, s in variants.items()}
    y, fold = res['B']['y'], res['B']['fold']
    nll = {n: NLL(r['probs'].mean(0), y) for n, r in res.items()}
    report = {'checked_date_local': '2026-11-03', 'protocol': __doc__.strip(),
              'variants': {n: oos.full_spec(s) for n, s in variants.items()}, 'information_channels': {}}
    for n in variants:
        e = oos.ensemble_metrics(res[n]['probs'], y)['ensemble']
        entry = {'ensemble_log_loss': e['log_loss'], 'accuracy': e['accuracy'], 'brier': e['brier']}
        if n != 'B':
            d = nll[n] - nll['B']
            entry['vs_B'] = {'cluster_bootstrap': cluster_ci(d, fold), 'fold_t': fold_t_ci(d, fold),
                             'congestion_S1': cluster_ci(d[res['B']['congestion_S1']], fold[res['B']['congestion_S1']])}
        if n in ('m1_plus_elo',):
            d = nll[n] - nll['elo_only']
            entry['vs_elo_only'] = {'cluster_bootstrap': cluster_ci(d, fold), 'fold_t': fold_t_ci(d, fold)}
        report['information_channels'][n] = entry
        print(n, round(e['log_loss'], 4), {k: [round(x, 4) for x in v['ci95']] if isinstance(v, dict) and 'ci95' in v else
                                            [round(x, 4) for x in v] for k, v in entry.get('vs_B', {}).items()},
              entry.get('vs_elo_only', {}).get('fold_t', {}).get('ci95', ''), flush=True)

    # Elo sanity: does a higher pre-match Elo gap predict home wins? (training seasons only)
    rows = [r for r in ts.read_rows() if r['split'] == 'train']
    gap = np.array([elo[(r['season'], r['date'], r['home'])][0] - elo[(r['season'], r['date'], r['home'])][1] for r in rows])
    home_win = np.array([r['ftr'] == 'H' for r in rows])
    report['elo_sanity_train'] = {'home_win_rate_by_gap_tercile': [float(home_win[m].mean()) for m in
                                  (gap < np.percentile(gap, 33), (gap >= np.percentile(gap, 33)) & (gap < np.percentile(gap, 67)),
                                   gap >= np.percentile(gap, 67))]}

    pw, pn, gates = gate_fallback(spec_m1, spec_b)
    pb = res['B']['probs']
    ens = lambda p: NLL(p.mean(0), y)
    d_with, d_without = ens(pw) - ens(pb), ens(pn) - ens(pb)
    report['gate_fallback'] = {
        'with_context_log_loss': float(ens(pw).mean()), 'without_context_log_loss': float(ens(pn).mean()),
        'tuned_B_log_loss': float(ens(pb).mean()),
        'without_minus_B': {'cluster_bootstrap': cluster_ci(d_without, fold), 'fold_t': fold_t_ci(d_without, fold)},
        'with_minus_B': {'cluster_bootstrap': cluster_ci(d_with, fold), 'fold_t': fold_t_ci(d_with, fold)},
        'reproduces_cached_B+M1': bool(np.allclose(pw, res['B+M1']['probs'], atol=1e-6)),
        'mean_abs_prob_change_when_context_removed': float(np.abs(pw.mean(0) - pn.mean(0)).mean()),
        'mean_gate_with_context_per_fold': [float(np.mean(g)) for g in gates]}
    g = report['gate_fallback']
    print('gate fallback: with', round(g['with_context_log_loss'], 4), 'without', round(g['without_context_log_loss'], 4),
          'B', round(g['tuned_B_log_loss'], 4), 'without-B fold t', [round(x, 4) for x in g['without_minus_B']['fold_t']['ci95']],
          'reproduces cache', g['reproduces_cached_B+M1'])
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
