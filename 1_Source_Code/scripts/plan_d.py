"""Plan D (post hoc, exploratory): a strength-anchored goal head, M2s.

M2 maps the hidden vector straight to expected goals. M2s keeps the same score matrix and likelihood but anchors
the expected goals on a classical Dixon-Coles prior and lets the network learn only the correction:

    log lambda_home = alpha * prior_home + delta_home(h),   log lambda_away = alpha * prior_away + delta_away(h)

prior_* are the log expected goals of a Dixon-Coles model fitted on results dated before the match (SP1 + SP2, time
decay xi as selected for the comparator); alpha is one learnable shrinkage (starts at 1) and the correction layer
starts at zero, so training starts exactly at the classical model and moves away from it only if the form features
(B) or the fixture-load context (M1) help. Because team strength is already in the prior, B+M1+M2s against B+M2s
measures what fixture load adds beyond team strength.

Two priors: 'frozen' (one fit per season, on everything before its first match; the same information as the
preregistered Dixon-Coles comparator) and 'rolling' (refit before every match date; the exploratory comparator).
Every training row's prior uses only earlier matches, exactly like the evaluation rows.

Not part of the preregistered analysis, nothing is tuned: the variants reuse the hyperparameters of B+M2 and
B+M1+M2 from configs/tuned_specs.json. Same 9 walk-forward folds (2016/17-2024/25, 3,420 matches), 5 seeds, ensemble.
2025/26 and 2026/27 are never loaded. Caches under data/results/plan_d/; writes data/results/plan_d.json.
Usage: plan_d.py
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import hashlib, inspect, json, sys
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data' / 'results' / 'plan_d'
OUT = ROOT / 'data' / 'results' / 'plan_d.json'
PRIORS = ('frozen', 'rolling')
BASE = {'B+M2s': 'B+M2', 'B+M1+M2s': 'B+M1+M2'}          # variant -> main variant whose tuned spec it reuses
WORKERS = 8
LOG_LAMBDA_RANGE = (-4.0, 3.0)                           # clamp of log expected goals (0.02 to 20 goals)

def _mods():
    import oos, models, fitting, train_m1 as m1, train_simple as ts, comparators as C
    from walk_forward import FOLDS, ORDER
    return oos, models, fitting, m1, ts, C, FOLDS, ORDER

def tuned_specs():
    return {k: v for k, v in json.loads((ROOT / 'configs' / 'tuned_specs.json').read_text(encoding='utf-8')).items()
            if not k.startswith('_')}

def selected_xi():
    return json.loads((ROOT / 'data' / 'results' / 'comparators_report.json').read_text(encoding='utf-8'))['selected_configs']['dc_xi']

# ---------------------------------------------------------------- Dixon-Coles prior
def season_prior(args):
    """Log expected goals (n, 2) of one season's matches from a Dixon-Coles fit on strictly earlier results, in the
    order of that season's rows in features_v1.csv. kind 'frozen': one fit before the season's first match;
    'rolling': refit (warm-started) before every match date."""
    season, kind, xi = args
    torch.set_num_threads(1)
    _, _, _, _, ts, C, _, ORDER = _mods()
    ms = C.dc_matches()                                              # warm-up, training and validation seasons only
    rows = [r for r in ts.read_rows() if r['season'] == season]
    model = C.DC({t for m in ms for t in (m['home'], m['away'])})
    out = np.empty((len(rows), 2), np.float32)
    dates = [min(r['date'] for r in rows)] if kind == 'frozen' else sorted({r['date'] for r in rows})
    for i, d in enumerate(dates):
        cutoff = date.fromisoformat(d)
        model.fit([m for m in ms if m['date'] < cutoff], cutoff, xi)
        sel = [j for j, r in enumerate(rows) if kind == 'frozen' or r['date'] == d]
        h = torch.tensor([model.idx[rows[j]['home']] for j in sel]); a = torch.tensor([model.idx[rows[j]['away']] for j in sel])
        with torch.no_grad():
            lh, la = model.lam(h, a)
        out[sel] = torch.log(torch.stack([lh, la], 1)).numpy()
    return season, kind, out

_FP = {}
def prior_fingerprint(kind):
    if kind not in _FP:
        _FP[kind] = _prior_fingerprint(kind)
    return _FP[kind]

def _prior_fingerprint(kind):
    _, _, _, _, ts, C, _, ORDER = _mods()
    h = hashlib.sha256(json.dumps({'kind': kind, 'xi': selected_xi(), 'seasons': ORDER}).encode())
    for fn in (season_prior, C.DC, C.dc_matches):
        h.update(inspect.getsource(fn).encode())
    for f in C.raw_files(ORDER[-1]) + [ts.FEATS, ROOT / 'scripts' / 'models.py']:
        h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode())
    return h.hexdigest()[:16]

def priors():
    """{kind: {(season, date, home): [log lambda_home, log lambda_away]}} for every training and validation season."""
    _, _, _, _, ts, _, _, ORDER = _mods()
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = {k: CACHE / f'prior_{k}_{prior_fingerprint(k)}.npz' for k in PRIORS}
    jobs = [(s, k, selected_xi()) for k in PRIORS if not paths[k].exists() for s in ORDER]
    if jobs:
        done = {}
        with ProcessPoolExecutor(WORKERS, initializer=_init) as ex:
            for season, kind, arr in ex.map(season_prior, jobs):
                done[(kind, season)] = arr
                print('  prior', kind, season, flush=True)
        for k in {j[1] for j in jobs}:
            np.savez_compressed(paths[k], **{s: done[(k, s)] for s in ORDER})
    out, all_rows = {}, ts.read_rows()
    for k in PRIORS:
        z, table = np.load(paths[k]), {}
        for s in ORDER:
            rows = [r for r in all_rows if r['season'] == s]           # same order as season_prior
            table.update({(r['season'], r['date'], r['home']): z[s][i] for i, r in enumerate(rows)})
        out[k] = table
    return out

# ---------------------------------------------------------------- model
def strength_model(spec, form_dim):
    """models.Model with the M2 head anchored on the prior: the last two input columns are the prior's log expected
    goals and bypass the trunk."""
    oos, models, _, m1, *_ = _mods()

    class StrengthModel(models.Model):
        def __init__(self):
            super().__init__(spec['kind'], form_dim, m1.FIELDS_PER_SIDE, m1.MASK_COLS, head='dc',
                             dropout=spec['dropout'], hidden=spec['hidden'])
            self.form_dim = form_dim
            self.alpha = nn.Parameter(torch.ones(()))                # shrinkage of the prior, starts at 1
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)   # correction starts at 0

        def forward(self, x, c, return_gate=False):
            h, g = self.hidden(x[:, :self.form_dim], c)
            log_lam = (self.alpha * x[:, self.form_dim:] + self.head(h)).clamp(*LOG_LAMBDA_RANGE)
            out = (torch.exp(log_lam[:, 0]), torch.exp(log_lam[:, 1]))
            return (out, g) if return_gate else out
    return StrengthModel()

_DATA = {}
def fold_inputs(v, spec, kind):
    """Inputs of fold v as for the main variants, with the prior's two columns appended unscaled to the form inputs."""
    oos, _, fitting, m1, ts, _, _, ORDER = _mods()
    if not _DATA:
        _DATA['rows'] = [r for r in ts.read_rows() if r['season'] in ORDER]
        _DATA['ctx'] = m1.read_context(oos.CONTEXTS[spec['context']])
        _DATA['prior'] = priors()
    parts = oos.fold_parts(_DATA['rows'], v)
    xs, cs, ys, gl = fitting.inputs(parts, _DATA['ctx'], spec)
    xs = {k: np.hstack([xs[k], np.array([_DATA['prior'][kind][(r['season'], r['date'], r['home'])] for r in p], np.float32)])
          for k, p in parts.items()}
    return xs, cs, ys, gl

def fit_fold(args):
    """Train every seed of one variant on one fold: (variant, prior kind, fold index, per-seed probs, alpha per seed)."""
    name, kind, fi = args
    oos, models, _, _, ts, _, FOLDS, _ = _mods()
    spec = oos.full_spec(tuned_specs()[BASE[name]])
    xs, cs, ys, gl = fold_inputs(FOLDS[fi], spec, kind)
    probs, alphas = [], []
    for seed in ts.SEEDS:
        torch.manual_seed(seed)
        model = strength_model(spec, xs['fit'].shape[1] - 2)
        model, _, _ = models.train(model, seed, xs, cs, ys, gl, lr=spec['lr'], weight_decay=spec['weight_decay'])
        probs.append(models.predict(model, xs['val'], cs['val'])[0])
        alphas.append(float(model.alpha))
    return name, kind, fi, np.stack(probs), alphas

def fingerprint(name, kind):
    oos, _, _, m1, ts, _, FOLDS, _ = _mods()
    h = hashlib.sha256(json.dumps({'spec': oos.full_spec(tuned_specs()[BASE[name]]), 'seeds': ts.SEEDS, 'folds': FOLDS,
                                   'prior': prior_fingerprint(kind), 'clamp': LOG_LAMBDA_RANGE}, sort_keys=True).encode())
    for fn in (strength_model, fold_inputs, fit_fold):
        h.update(inspect.getsource(fn).encode())
    for f in oos.FINGERPRINT_FILES + [ROOT / 'scripts' / 'fitting.py', m1.CTX]:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]

def _init():
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parent))

def predictions():
    """{(variant, prior kind): {'probs': (seeds, N, 3), 'alpha': (folds, seeds)}}; trains what is not cached."""
    FOLDS = _mods()[6]
    priors()                                                         # build once, before the workers start
    keys = [(n, k) for k in PRIORS for n in BASE]
    paths = {key: CACHE / f"{key[0].replace('+', '_')}_{key[1]}_{fingerprint(*key)}.npz" for key in keys}
    jobs = [(n, k, fi) for (n, k) in keys if not paths[(n, k)].exists() for fi in range(len(FOLDS))]
    if jobs:
        parts = {}
        with ProcessPoolExecutor(WORKERS, initializer=_init) as ex:
            for name, kind, fi, p, al in ex.map(fit_fold, jobs):
                parts[(name, kind, fi)] = (p, al)
                print(' ', name, kind, FOLDS[fi], 'done', flush=True)
        for key in {(j[0], j[1]) for j in jobs}:
            np.savez_compressed(paths[key], probs=np.concatenate([parts[(*key, fi)][0] for fi in range(len(FOLDS))], axis=1),
                                alpha=np.array([parts[(*key, fi)][1] for fi in range(len(FOLDS))]))
    return {key: dict(np.load(paths[key])) for key in keys}

# ---------------------------------------------------------------- report
def report(pred):
    oos, _, _, m1, ts, C, FOLDS, _ = _mods()
    import plan_c
    from walk_forward_m1 import cluster_ci, fold_t_ci
    from comparators_report import delta_rule
    from analysis import subset_masks, val_rows
    main = {k: oos.run(s, verbose=False) for k, s in tuned_specs().items()}
    y, fold = main['B']['y'], main['B']['fold']
    xi = selected_xi()
    P = {'B': main['B']['probs'].mean(0), 'B+M2': main['B+M2']['probs'].mean(0), 'B+M1+M2': main['B+M1+M2']['probs'].mean(0),
         "B'+M2": plan_c.predictions()["B'+M2"].mean(0),
         'Dixon-Coles (frozen)': C.load_cached(f'dc_frozen_xi{xi}').mean(0),
         'Dixon-Coles (rolling)': C.load_cached(f'dc_rolling_xi{xi}').mean(0)}
    for (name, kind), r in pred.items():
        P[f'{name} [{kind} prior]'] = r['probs'].mean(0)
    nll = lambda p: -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))
    ll = {k: nll(p) for k, p in P.items()}
    hit = {k: (p.argmax(1) == y).astype(float) for k, p in P.items()}
    conf = fold == fold.max()
    masks = subset_masks(val_rows(), m1.read_context(oos.CONTEXTS['v2']), y)

    def versus(a, b, mask=None):
        mk = np.ones(len(y), bool) if mask is None else mask
        acc = fold_t_ci((hit[a] - hit[b])[mk], fold[mk])
        return {'n': int(mk.sum()), 'log_loss': {'fold_t': fold_t_ci((ll[a] - ll[b])[mk], fold[mk]),
                                                 'cluster_bootstrap': cluster_ci((ll[a] - ll[b])[mk], fold[mk])},
                'accuracy': {'mean': acc['mean'], 'ci95': acc['ci95']},
                'confirmation_2024_25_log_loss': float((ll[a] - ll[b])[mk & conf].mean())}

    rep = {'protocol': __doc__.strip(), 'n': int(len(y)), 'dc_xi': xi, 'models': {}, 'comparisons': {}, 'alpha': {}}
    for k, p in P.items():
        m_all, m_conf = ts.metrics(p, y), ts.metrics(p[conf], y[conf])
        rep['models'][k] = {'all_9_folds': {x: m_all[x] for x in ('log_loss', 'brier', 'accuracy')},
                            'confirmation_2024_25': {x: m_conf[x] for x in ('log_loss', 'brier', 'accuracy')},
                            'draw_rule': delta_rule(p, y, fold)}
    for kind in PRIORS:
        dc, a, b = f'Dixon-Coles ({kind})', f'B+M2s [{kind} prior]', f'B+M1+M2s [{kind} prior]'
        rep['comparisons'][kind] = {
            'network correction on the prior: B+M2s - Dixon-Coles': versus(a, dc),
            'with M1 as well: B+M1+M2s - Dixon-Coles': versus(b, dc),
            'M1 beyond team strength: B+M1+M2s - B+M2s': versus(b, a),
            'M1 beyond team strength, by subset': {s: versus(b, a, masks[s]) for s in
                                                   ('congestion_S1', 'congestion_S2', 'season_first_half', 'season_second_half')},
            "against the Elo-input network: B+M1+M2s - B'+M2": versus(b, "B'+M2"),
            'against the preregistered system: B+M1+M2s - B+M1+M2': versus(b, 'B+M1+M2')}
        for name in BASE:
            al = pred[(name, kind)]['alpha']
            rep['alpha'][f'{name} [{kind} prior]'] = {'mean': float(al.mean()), 'min': float(al.min()), 'max': float(al.max())}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')

    print(f"\n{'model':30s} LL9    acc9   LL 24/25 acc 24/25  F1 (rule, 2-9)")
    for k, e in rep['models'].items():
        a, c = e['all_9_folds'], e['confirmation_2024_25']
        print(f"{k:30s} {a['log_loss']:.4f} {a['accuracy']:.4f} {c['log_loss']:.4f}   {c['accuracy']:.4f}     "
              f"{e['draw_rule']['folds_2_9_sequential']['macro_f1']:.3f}")
    for kind, comps in rep['comparisons'].items():
        print(f'\n[{kind} prior]')
        flat = {k: v for k, v in comps.items() if 'log_loss' in v}
        flat.update({f'  M1 on {s}': v for s, v in comps['M1 beyond team strength, by subset'].items()})
        for k, v in flat.items():
            t, ac = v['log_loss']['fold_t'], v['accuracy']
            print(f"  {k:58s} n={v['n']:4d} LL {t['mean']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] {t['folds_below_zero']}/9 | "
                  f"acc {ac['mean'] * 100:+.2f} [{ac['ci95'][0] * 100:+.2f}, {ac['ci95'][1] * 100:+.2f}] | 24/25 LL {v['confirmation_2024_25_log_loss']:+.4f}")
    print('\nalpha (shrinkage of the prior):', json.dumps(rep['alpha']))

if __name__ == '__main__':
    _init()
    report(predictions())
