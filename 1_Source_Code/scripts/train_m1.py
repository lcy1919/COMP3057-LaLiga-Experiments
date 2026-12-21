"""B+M1: the basic MLP plus the gated pre-match context encoder, inputs from context_v2.

Same protocol as train_simple: fit 2013/14-2022/23, early stop on 2023/24 log loss, report 2024/25 only; fixed
hyperparameters (no tuning on the validation season); 5 seeds; argmax decisions. 2025/26 and 2026/27 are never loaded.
Main M1 configuration (decided 2026-10-26): schedule inputs only; absences are kept as ablations.
Variants trained by the same loop: B, B+M1 (schedule), B+M1+absence, B+M1 absence only, B+concat (schedule).
"""
from pathlib import Path
import csv, json, math
import numpy as np
import torch
import train_simple as ts
import models
from pilot_check import TRAIN_SEASONS, EARLY_STOP_SEASON, VAL_SEASON

ROOT = Path(__file__).resolve().parents[1]
CTX = ROOT / 'data' / 'processed' / 'context_v2.csv'           # v1 fields unchanged, plus absence deviations
OUT = ROOT / 'data' / 'results' / 'b_m1_val_2026-10-26.json'
PREV = ['league', 'ucl', 'uel_uecl', 'cup', 'none']           # supercup and other -> cup; blank -> none
CTX_NAMES = (['log_rest', 'n7', 'n14'] + ['prev_' + p for p in PREV] +
             ['log_league_rest', 'susp_w', 'inj_w', 'sched_ok', 'susp_ok', 'inj_ok'])
SCHEDULE = [i for i, n in enumerate(CTX_NAMES) if n in ('log_rest', 'n7', 'n14', 'sched_ok') or n.startswith('prev_')]
ABSENCE = [i for i, n in enumerate(CTX_NAMES) if n in ('susp_w', 'inj_w', 'susp_ok', 'inj_ok')]
LOAD = [i for i, n in enumerate(CTX_NAMES) if n in ('log_rest', 'n7', 'n14', 'log_league_rest')]   # how much / how recently
COMP = [i for i, n in enumerate(CTX_NAMES) if n.startswith('prev_')]                              # previous competition type
CONTINUOUS = [i for i, n in enumerate(CTX_NAMES) if n in ('log_rest', 'n7', 'n14', 'log_league_rest', 'susp_w', 'inj_w')]
MASK_OF = {'log_rest': 'sched_ok', 'n7': 'sched_ok', 'n14': 'sched_ok', 'susp_w': 'susp_ok', 'inj_w': 'inj_ok'}
FIELDS_PER_SIDE = len(CTX_NAMES)

ABSENCE_SOURCE = {'raw': {'susp_w': 'susp_w', 'inj_w': 'inj_w', 'susp_ok': 'susp_ok', 'inj_ok': 'inj_ok'},
                  # deviation from the club's own recent level (removes the team-strength confound)
                  'dev': {'susp_w': 'susp_dev', 'inj_w': 'inj_dev', 'susp_ok': 'susp_dev_ok', 'inj_ok': 'inj_dev_ok'}}

def side_vector(r, p, absence='raw'):
    """One team's raw context inputs; unobserved values are 0 and their mask says so. `absence` picks the absence
    columns that fill the susp_w / inj_w slots and their masks."""
    src = ABSENCE_SOURCE[absence]
    ok = {'sched_ok': r[p + 'sched_ok'] == '1', 'susp_ok': r[p + src['susp_ok']] == '1', 'inj_ok': r[p + src['inj_ok']] == '1'}
    num = lambda k: float(r[p + k]) if r[p + k] != '' else 0.0
    prev = r[p + 'prev_comp'] or 'none'
    prev = 'cup' if prev in ('supercup', 'other') else prev
    lr = r[p + 'league_rest_days']
    return ([math.log1p(min(num('rest_days'), 14)) if ok['sched_ok'] else 0.0, num('n7'), num('n14')] +
            [float(prev == c) for c in PREV] +
            [math.log1p(min(float(lr), 14)) if lr != '' else math.log1p(14),
             num(src['susp_w']), num(src['inj_w']), float(ok['sched_ok']), float(ok['susp_ok']), float(ok['inj_ok'])])

def read_context(path=CTX):
    return {(r['season'], r['date'], r['home']): r for r in csv.DictReader(open(path, encoding='utf-8'))}

def load():
    rows = ts.read_rows()
    return matrices({'fit': [r for r in rows if r['season'] in TRAIN_SEASONS and r['season'] != EARLY_STOP_SEASON],
                     'stop': [r for r in rows if r['season'] == EARLY_STOP_SEASON],
                     'val': [r for r in rows if r['season'] == VAL_SEASON]}, read_context())

def matrices(parts, ctx, absence='raw'):
    """Form inputs, standardised context inputs, labels and benchmark masks; all scaling from the fit split."""
    xs, ys = ts.make_matrices(parts)
    cs = {k: np.array([side_vector(ctx[(r['season'], r['date'], r['home'])], 'h_', absence) +
                       side_vector(ctx[(r['season'], r['date'], r['home'])], 'a_', absence) for r in v], dtype=np.float32)
          for k, v in parts.items()}
    # a source never observed in the fit split (injuries before 2020/21) is unobservable in every split of this fold:
    # otherwise untrained weights would read it at evaluation time
    for mask_name in ('sched_ok', 'susp_ok', 'inj_ok'):
        cols = [side + CTX_NAMES.index(n) for side in (0, FIELDS_PER_SIDE)
                for n in [mask_name] + [k for k, m in MASK_OF.items() if m == mask_name]]
        if not cs['fit'][:, cols[0]].any() and not cs['fit'][:, cols[len(cols) // 2]].any():
            for k in cs:
                cs[k][:, cols] = 0
    # standardise continuous inputs with fit-split statistics over observed values only, keep unobserved at 0
    for side in (0, FIELDS_PER_SIDE):
        for i in CONTINUOUS:
            j = side + i
            mask_name = MASK_OF.get(CTX_NAMES[i])
            obs = (cs['fit'][:, side + CTX_NAMES.index(mask_name)] == 1) if mask_name else np.ones(len(cs['fit']), bool)
            if not obs.any():
                continue                                        # zeroed above
            mu, sd = cs['fit'][obs, j].mean(), cs['fit'][obs, j].std() + 1e-6
            for k in cs:
                keep = (cs[k][:, side + CTX_NAMES.index(mask_name)] == 1) if mask_name else 1.0
                cs[k][:, j] = (cs[k][:, j] - mu) / sd * keep
    subsets = {k: {'congestion_S1': np.array([any(ctx[(r['season'], r['date'], r['home'])][p + 'sched_ok'] == '1' and
                                                  int(ctx[(r['season'], r['date'], r['home'])][p + 'rest_days']) <= 3
                                                  for p in ('h_', 'a_')) for r in v]),
                   'absence_ge_1': np.array([any(c[p + 'inj_ok'] == '1' and float(c[p + 'inj_w']) + float(c[p + 'susp_w']) >= 1
                                                 for p in ('h_', 'a_')) for c in (ctx[(r['season'], r['date'], r['home'])] for r in v)])}
               for k, v in parts.items()}
    return xs, cs, ys, subsets

MASK_COLS = [CTX_NAMES.index(k) for k in ('sched_ok', 'susp_ok', 'inj_ok')]

def Model(kind, head='softmax', dropout=0.3, hidden=32):
    """kind: 'b' (basic MLP), 'gated' (B+M1), 'concat' (context appended to the MLP input); see models.Model."""
    return models.Model(kind, len(ts.FEATURES), FIELDS_PER_SIDE, MASK_COLS, head=head, dropout=dropout, hidden=hidden)

def drop(cs, idx):
    """Ablation: zero the listed per-side inputs (values and masks) on both sides."""
    out = {k: v.copy() for k, v in cs.items()}
    for k in out:
        out[k][:, idx] = 0
        out[k][:, [FIELDS_PER_SIDE + i for i in idx]] = 0
    return out

def train(kind, seed, xs, cs, ys, max_epochs=300, patience=20):
    torch.manual_seed(seed)
    model, epochs, _ = models.train(Model(kind), seed, xs, cs, ys, max_epochs=max_epochs, patience=patience)
    return model, epochs

def predict(model, x, c):
    return models.predict(model, x, c)[0]

def paired_bootstrap(p_a, p_b, y, n=2000, seed=0):
    """95% CI of per-match log-loss and accuracy differences (a - b) on the validation season."""
    rng = np.random.default_rng(seed)
    ll = lambda p: -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))
    d_ll = ll(p_a) - ll(p_b)
    d_acc = (p_a.argmax(1) == y).astype(float) - (p_b.argmax(1) == y).astype(float)
    idx = rng.integers(0, len(y), (n, len(y)))
    ci = lambda d: [float(d.mean()), *map(float, np.percentile(d[idx].mean(1), [2.5, 97.5]))]
    return {'log_loss_diff_mean_ci': ci(d_ll), 'accuracy_diff_mean_ci': ci(d_acc)}

def main():
    xs, cs, ys, subsets = load()
    yv = ys['val']
    schedule_only = drop(cs, ABSENCE)
    variants = {'B': ('b', cs), 'B+M1': ('gated', schedule_only), 'B+M1+absence': ('gated', cs),
                'B+M1_absence_only': ('gated', drop(cs, SCHEDULE)), 'B+concat': ('concat', schedule_only)}
    report = {'checked_date_local': '2026-10-26',
              'protocol': 'fit 2013/14-2022/23, early stop 2023/24 log loss, report 2024/25 only; lr 1e-3, dropout 0.3, '
                          'wd 1e-4, batch 128, patience 20; 5 seeds; argmax; no tuning on validation',
              'context_inputs_per_side': CTX_NAMES,
              'rows': {k: int(len(v)) for k, v in ys.items()},
              'val_subset_sizes': {k: int(v.sum()) for k, v in subsets['val'].items()}}
    probs = {}
    for name, (kind, c) in variants.items():
        runs, ps, gates, perm = [], [], [], []
        for seed in ts.SEEDS:
            model, epochs = train(kind, seed, xs, c, ys)
            p = predict(model, xs['val'], c['val'])
            m = ts.metrics(p, yv); m['epochs'] = epochs
            runs.append(m); ps.append(p)
            if kind == 'gated':
                with torch.no_grad():
                    _, g = model(torch.tensor(xs['val']), torch.tensor(c['val']), return_gate=True)
                gates.append(float(g.mean()))
                # permutation control: shuffle whole context rows across validation matches
                shuffled = c['val'][np.random.default_rng(seed).permutation(len(yv))]
                perm.append(ts.metrics(predict(model, xs['val'], shuffled), yv)['log_loss'])
        probs[name] = np.mean(ps, 0)
        entry = {'mean_std': {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))]
                              for k in ('accuracy', 'macro_f1', 'log_loss', 'brier')},
                 'recall': {c_: float(np.mean([r['recall'][c_] for r in runs])) for c_ in ts.CLASSES},
                 'epochs': [r['epochs'] for r in runs],
                 'subsets_seed_mean': {s: {k: float(np.mean([ts.metrics(p[mask], yv[mask])[k] for p in ps]))
                                           for k in ('accuracy', 'log_loss')}
                                       for s, mask in subsets['val'].items()}}
        if gates:
            entry['mean_gate_val'] = [float(np.mean(gates)), float(np.std(gates))]
            entry['log_loss_with_shuffled_context'] = float(np.mean(perm))
        report[name] = entry
        print(name, {k: [round(v, 4) for v in s] for k, s in entry['mean_std'].items()}, 'epochs', entry['epochs'],
              'gate', entry.get('mean_gate_val'), 'shuffled', entry.get('log_loss_with_shuffled_context'))
    report['paired_vs_B_seed_averaged_probs'] = {n: paired_bootstrap(probs[n], probs['B'], yv)
                                                 for n in variants if n != 'B'}
    for s, mask in subsets['val'].items():
        report['paired_vs_B_on_' + s] = paired_bootstrap(probs['B+M1'][mask], probs['B'][mask], yv[mask])
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k.startswith('paired') or k == 'val_subset_sizes'}, indent=1))

if __name__ == '__main__':
    main()
