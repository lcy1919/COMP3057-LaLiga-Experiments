"""Check that this folder reproduces the project's results. Run from 1_Source_Code:

    .venv/Scripts/python tools/verify_reproduction.py            # about 2 minutes
    .venv/Scripts/python tools/verify_reproduction.py --figures  # also regenerates the report figures and numbers

Checks, each printed as PASS or FAIL:
  1. freeze record: every hashed code, data and settings file matches configs/frozen.json, except the
     preregistration documents translated into English for this submission (see configs/TRANSLATION_NOTE.md)
  2. held-out season 2025/26: log loss, accuracy and macro F1 of every model, recomputed from the saved
     predictions, equal the recorded results (main, plan C and plan E reports)
  3. hypotheses: the paired bootstrap of H1-H3 (with Holm) and H4, recomputed from the saved predictions with the
     recorded seed, equals the recorded intervals and p-values
  4. single-match predictions: predict.py gives the recorded probabilities for Real Madrid v Barcelona, 2024-10-26,
     for B, B+M1, B+M2, B+M1+M2 and E*
  5. (--figures) tools/report_figures.py rebuilds ../3_Project_Report/numbers.json, every number of the report's
     main table, identically

The full retraining check is separate and slower (30-40 min on a CPU): `scripts/final_test.py --dry-run` refits
every model on the 2024/25 rehearsal and requires the predictions to equal the walk-forward caches (to 1e-6).
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import final_test as F, train_simple as ts                     # noqa: E402
from comparators import nll                                      # noqa: E402

TRANSLATED = {f'configs/preregistration{s}.md' for s in ('', '_addendum_2026-11-03', '_addendum2_2026-11-03', '_addendum3_2026-11-15',
                                                          '_addendum4_2026-11-25', '_addendum5_2026-11-25', '_addendum6_2026-12-10')}
TRANSLATED.add('scripts/archive_project_to_obsidian.py')       # Chinese folder names written as \u escapes; same behaviour
EXPECTED = {'B': (0.354, 0.221, 0.425), 'B+M1': (0.375, 0.243, 0.382), 'B+M2': (0.401, 0.240, 0.359),
            'B+M1+M2': (0.373, 0.249, 0.378), 'E*': (0.53, 0.23, 0.25)}
results = []

def check(name, ok, detail=''):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f'  ({detail})' if detail else ''), flush=True)

def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol

def freeze_record():
    frozen = json.loads(F.FROZEN.read_text(encoding='utf-8'))
    third_party = {'data/external/2026-10-26_round3/tm_game_lineups.csv.gz', 'data/external/2026-10-26_round3/tm_appearances.csv.gz',
                   'data/external/tabpfn_weights/v2/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt'}
    try:
        bad = F.frozen_mismatches(frozen)
    except FileNotFoundError:                                   # hashing stops at the first absent third-party file
        now = {}
        for f in F.hashed_files():
            if f.exists():
                now[F.rel(f)] = F.sha(f)
        bad = [f'{p}: {"missing" if p not in now else "changed"}' for p, h in frozen['files_sha256'].items() if now.get(p) != h]
    absent = [b for b in bad if b.split(':')[0] in third_party and b.endswith('missing')]
    other = [b for b in bad if b.split(':')[0] not in TRANSLATED and b not in absent]
    note = f'; {len(absent)} third-party files absent (see HOSTING.md)' if absent else ''
    check('1 freeze record: code, data and settings match frozen.json', not other,
          f'{len(frozen["files_sha256"])} hashed files; differing only in the {len(bad) - len(absent)} translated documents{note}'
          if not other else '; '.join(other[:5]))

def test_season():
    y = np.array([ts.CLASSES.index(r['ftr']) for r in F.split(F.TEST)['val']])
    n_checked, worst = 0, []
    for rep in ('main_test', 'plan_c_test', 'plan_e_test'):
        j = json.loads((ROOT / 'data/results/final' / f'{rep}.json').read_text(encoding='utf-8'))
        z = np.load(ROOT / 'data/results/final' / f'{rep}_predictions.npz')
        for k in z.files:
            if k not in j['models']:
                continue
            m, r = ts.metrics(z[k], y), j['models'][k]
            for key, got, want in (('log_loss', m['log_loss'], r['log_loss']),
                                   ('accuracy', m['accuracy'], r['argmax']['accuracy']),
                                   ('macro_f1', m['macro_f1'], r['argmax']['macro_f1'])):
                n_checked += 1
                if not close(got, want):
                    worst.append(f'{rep}/{k}/{key}: {got} vs {want}')
    check('2 test season 2025/26: metrics recomputed from saved predictions', not worst,
          f'{n_checked} values, 380 matches' if not worst else '; '.join(worst[:4]))
    return y

def hypotheses(y):
    j = json.loads((ROOT / 'data/results/final/main_test.json').read_text(encoding='utf-8'))
    z = np.load(ROOT / 'data/results/final/main_test_predictions.npz')
    raw, bad = {}, []
    for h, k in F.HYPOTHESES.items():
        b = F.paired_bootstrap(nll(z[k], y) - nll(z['B'], y))
        rec = j['hypotheses'][h]['test_2025_26']
        if not (close(b['mean'], rec['mean']) and all(close(a, c) for a, c in zip(b['ci95'], rec['ci95']))
                and close(b['p_one_sided'], rec['p_one_sided'])):
            bad.append(h)
        raw[h] = b['p_one_sided']
    for h, p in F.holm(raw).items():
        if not close(p, j['hypotheses'][h]['test_2025_26']['p_holm']):
            bad.append(h + ' Holm')
    e = json.loads((ROOT / 'data/results/final/plan_e_test.json').read_text(encoding='utf-8'))
    ze = np.load(ROOT / 'data/results/final/plan_e_test_predictions.npz')
    b4, rec = F.paired_bootstrap(nll(ze['E*'], y) - nll(ze['B'], y)), e['H4']['test_2025_26']
    if not (close(b4['mean'], rec['mean']) and close(b4['p_one_sided'], rec['p_one_sided'])):
        bad.append('H4')
    check('3 hypotheses H1-H3 (Holm) and H4 recomputed', not bad,
          f"H4: {b4['mean']:+.4f} [{b4['ci95'][0]:+.4f}, {b4['ci95'][1]:+.4f}], p = {b4['p_one_sided']:.4f}" if not bad else ', '.join(bad))

def predictions():
    import predict as P, extra_data as X
    bad, skipped = [], ''
    for v, want in EXPECTED.items():
        if v == 'E*' and not X.LINEUPS.exists():                  # third-party line-ups not present (GitHub copy)
            skipped = ' (E* skipped: needs the Transfermarkt line-up table, see HOSTING.md)'
            continue
        r = P.predict_e_star('Real Madrid', 'Barcelona', '2024-10-26') if v == 'E*' else P.predict_match('Real Madrid', 'Barcelona', '2024-10-26', v)
        got = tuple(r['probabilities'][c] for c in ts.CLASSES)
        if any(abs(g - w) > 0.006 for g, w in zip(got, want)):
            bad.append(f'{v}: {got}')
    check('4 predict.py, Real Madrid v Barcelona 2024-10-26, five systems', not bad, '; '.join(bad) + skipped)

def figures():
    path = ROOT.parent / '3_Project_Report' / 'numbers.json'
    if not path.exists():                                        # the GitHub copy has no report folder
        print('SKIP  5 report numbers (no ../3_Project_Report/numbers.json to compare with)')
        return
    before = json.loads(path.read_text(encoding='utf-8'))
    r = subprocess.run([sys.executable, str(ROOT / 'tools' / 'report_figures.py')], cwd=ROOT, capture_output=True, text=True)
    after = json.loads(path.read_text(encoding='utf-8'))
    check('5 report figures and numbers.json rebuilt identically', r.returncode == 0 and before == after,
          r.stderr[-300:] if r.returncode else ('' if before == after else 'numbers.json differs'))

if __name__ == '__main__':
    freeze_record()
    y = test_season()
    hypotheses(y)
    predictions()
    if '--figures' in sys.argv:
        figures()
    print(f'\n{sum(results)} of {len(results)} checks passed')
    sys.exit(0 if all(results) else 1)
