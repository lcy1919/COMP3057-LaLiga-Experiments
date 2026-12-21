"""Plan C (post hoc, exploratory; decision D12, configs/preregistration_addendum_2026-11-03.md).

B' = the basic MLP with both teams' pre-match Elo appended to the 16 form features (18 inputs). M1 and M2 are then
redone on B': B', B'+M1, B'+M2, B'+M1+M2. This is NOT part of the preregistered analysis: hypotheses H1-H3 and the
final system keep B as defined. Nothing here is tuned; every variant reuses the hyperparameters that
configs/tuned_specs.json selected for the matching main variant.

Same protocol as the main variants (oos.py): 9 walk-forward folds 2016/17-2024/25 (fit 2013/14 .. v-2, early-stop on
v-1, predict v; 3,420 matches), 5 seeds, the final system is the seed ensemble. 2025/26 and 2026/27 are never loaded.
Elo settings are the frozen ones of scripts/elo.py; Elo is standardised with fit-split statistics like every input.

Predictions are cached under data/results/plan_c/ (fingerprint: spec, seeds, folds, the fitting code, the shared
model/feature code and the input files). Writes data/results/plan_c.json.
Usage: plan_c.py
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv, glob, hashlib, inspect, json, sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data' / 'results' / 'plan_c'
OUT = ROOT / 'data' / 'results' / 'plan_c.json'
TUNED = ROOT / 'configs' / 'tuned_specs.json'
MAIN = ['B', 'B+M1', 'B+M2', 'B+M1+M2']               # main variant whose tuned spec each B' variant reuses
PRIME = {v: v.replace('B', "B'", 1) for v in MAIN}
WORKERS = 8

def _mods():
    import oos, models, train_m1 as m1, train_simple as ts, elo
    from walk_forward import FOLDS
    return oos, models, m1, ts, elo, FOLDS

def tuned_specs():
    return {k: v for k, v in json.loads(TUNED.read_text(encoding='utf-8')).items() if not k.startswith('_')}

_ELO = {}
def elo_inputs(row):
    """[home Elo, away Elo] before kickoff. elo.py stores Elo / 100 in the susp_w slot of its context file."""
    if not _ELO:
        elo = _mods()[4]
        if not elo.ELO.exists():
            raise FileNotFoundError(f'{elo.ELO} is missing; build it with elo.build_elo()')
        with open(elo.ELO, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                _ELO[(r['season'], r['date'], r['home'])] = [float(r['h_susp_w']) * 100, float(r['a_susp_w']) * 100]
    return _ELO[(row['season'], row['date'], row['home'])]

_ROWS = {}
def fold_inputs(v, spec):
    """18-d inputs, context inputs (as the main variants, with the spec's drop applied), labels and goals of fold v."""
    import fitting
    oos, _, m1, ts, _, _ = _mods()
    if not _ROWS:
        from walk_forward import ORDER
        _ROWS['rows'] = [r for r in ts.read_rows() if r['season'] in ORDER]
        _ROWS['ctx'] = m1.read_context(oos.CONTEXTS[spec['context']])
    return fitting.inputs(oos.fold_parts(_ROWS['rows'], v), _ROWS['ctx'], spec, elo_inputs)

def fit_fold(args):
    """Train every seed of one B' variant on one fold; returns (variant, fold index, per-seed probabilities)."""
    import fitting
    name, fi = args
    oos, _, _, _, _, FOLDS = _mods()
    s = oos.full_spec(tuned_specs()[name])
    return name, fi, fitting.fit_seeds(s, *fold_inputs(FOLDS[fi], s))[0]

def fingerprint(name):
    oos, _, m1, ts, elo, FOLDS = _mods()
    h = hashlib.sha256(json.dumps({'spec': oos.full_spec(tuned_specs()[name]), 'seeds': ts.SEEDS, 'folds': FOLDS},
                                  sort_keys=True).encode())
    for fn in (elo_inputs, fold_inputs, fit_fold):                        # the code that determines the predictions
        h.update(inspect.getsource(fn).encode())
    for f in oos.FINGERPRINT_FILES + [ROOT / 'scripts' / 'fitting.py', m1.CTX, elo.ELO]:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]

def _init():
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parent))

def predictions():
    """{B' variant: probs (seeds, N, 3)} over all folds, computing in parallel whatever is not cached."""
    FOLDS = _mods()[5]
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = {v: CACHE / f"{v.replace('+', '_')}_{fingerprint(v)}.npz" for v in MAIN}
    jobs = [(v, fi) for v in MAIN if not paths[v].exists() for fi in range(len(FOLDS))]
    if jobs:
        parts = {}
        with ProcessPoolExecutor(WORKERS, initializer=_init) as ex:
            for name, fi, p in ex.map(fit_fold, jobs):
                parts[(name, fi)] = p
                print(' ', PRIME[name], FOLDS[fi], 'done', flush=True)
        for v in {n for n, _ in jobs}:
            np.savez_compressed(paths[v], probs=np.concatenate([parts[(v, fi)] for fi in range(len(FOLDS))], axis=1))
    return {PRIME[v]: np.load(paths[v])['probs'] for v in MAIN}

def comparator(pattern):
    """Ensemble probabilities of one cached phase-4 comparator (read-only: never triggers a refit)."""
    files = glob.glob(str(ROOT / 'data' / 'results' / 'comparators' / pattern))
    if len(files) != 1:
        raise FileNotFoundError(f'expected exactly one cached comparator matching {pattern}, found {len(files)}')
    return np.load(files[0])['probs'].mean(0)

def nll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))

def two_by_two(d, fold):
    """Per-match 2x2 contrasts on B' (lower log loss is better) with fold-level t intervals."""
    from walk_forward_m1 import fold_t_ci
    b, m1_, m2_, both = (d[PRIME[v]] for v in MAIN)
    return {'M1_main_effect': fold_t_ci(((m1_ - b) + (both - m2_)) / 2, fold),
            'M2_main_effect': fold_t_ci(((m2_ - b) + (both - m1_)) / 2, fold),
            'interaction': fold_t_ci((both - m2_) - (m1_ - b), fold)}

def report(prime):
    oos, _, _, ts, _, _ = _mods()
    from walk_forward_m1 import cluster_ci, fold_t_ci
    from comparators_report import delta_rule, match_ci
    main = {k: oos.run(s, verbose=False) for k, s in tuned_specs().items()}
    y, fold = main['B']['y'], main['B']['fold']
    xi = json.loads((ROOT / 'data' / 'results' / 'comparators_report.json').read_text(encoding='utf-8'))['selected_configs']['dc_xi']
    P = {**{k: v['probs'].mean(0) for k, v in main.items()}, **{k: p.mean(0) for k, p in prime.items()},
         'Dixon-Coles (frozen)': comparator(f'dc_frozen_xi{xi}_*.npz'), 'Elo + logistic regression': comparator('elo_*.npz')}
    for k in ("B'+M2", "B'+M1+M2"):
        P[f'average of {k} and Dixon-Coles'] = (P[k] + P['Dixon-Coles (frozen)']) / 2
    ll = {k: nll(p, y) for k, p in P.items()}
    hit = {k: (p.argmax(1) == y).astype(float) for k, p in P.items()}
    conf = fold == fold.max()

    def versus(k, base):
        acc = fold_t_ci(hit[k] - hit[base], fold)
        acc['folds_above_zero'] = int(sum((hit[k] - hit[base])[fold == f].mean() > 0 for f in np.unique(fold)))
        del acc['folds_below_zero']
        return {'log_loss': {'cluster_bootstrap': cluster_ci(ll[k] - ll[base], fold), 'fold_t': fold_t_ci(ll[k] - ll[base], fold),
                             'confirmation_match_bootstrap': match_ci((ll[k] - ll[base])[conf])},
                'accuracy': acc}

    rep = {'protocol': __doc__.strip(), 'n': int(len(y)), 'elo_inputs': ['home pre-match Elo', 'away pre-match Elo'],
           'specs': {PRIME[v]: oos.full_spec(tuned_specs()[v]) for v in MAIN}, 'models': {}}
    for k, p in P.items():
        m_all, m_conf = ts.metrics(p, y), ts.metrics(p[conf], y[conf])
        e = {'all_9_folds': {x: m_all[x] for x in ('log_loss', 'brier', 'accuracy')},
             'confirmation_2024_25': {x: m_conf[x] for x in ('log_loss', 'brier', 'accuracy')},
             'draw_rule': delta_rule(p, y, fold)}
        for base in ('B', "B'", 'B+M1+M2', 'Dixon-Coles (frozen)'):
            if k != base:
                e[f'vs {base}'] = versus(k, base)
        rep['models'][k] = e
    rep["ablation_2x2_on_B'"] = {'all_9_folds': two_by_two(ll, fold),
                                 'log_loss': {k: float(ll[k].mean()) for k in prime},
                                 'confirmation_2024_25_log_loss': {k: float(ll[k][conf].mean()) for k in prime}}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f"{'model':42s} LL9    acc9   LLconf accconf | LL vs B' fold-t (folds better) | acc vs B' pts | F1 seq d 2-9")
    for k, e in rep['models'].items():
        a, c = e['all_9_folds'], e['confirmation_2024_25']
        line = f"{k:42s} {a['log_loss']:.4f} {a['accuracy']:.4f} {c['log_loss']:.4f} {c['accuracy']:.4f} | "
        if "vs B'" in e:
            t, ac = e["vs B'"]['log_loss']['fold_t'], e["vs B'"]['accuracy']
            line += (f"{t['mean']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] {t['folds_below_zero']}/9 | "
                     f"{ac['mean'] * 100:+.2f} [{ac['ci95'][0] * 100:+.2f}, {ac['ci95'][1] * 100:+.2f}] {ac['folds_above_zero']}/9 | ")
        else:
            line += ' ' * 34 + '| ' + ' ' * 26 + '| '
        print(line + f"{e['draw_rule']['folds_2_9_sequential']['macro_f1']:.3f}")
    print(json.dumps(rep["ablation_2x2_on_B'"]['all_9_folds'], indent=1))

if __name__ == '__main__':
    _init()
    report(predictions())
