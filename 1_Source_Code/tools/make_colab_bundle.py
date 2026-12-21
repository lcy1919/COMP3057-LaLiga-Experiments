"""Package what scripts/plan_e.py needs into one zip for Google Colab, and write the notebook that runs it.

    .venv/Scripts/python tools/make_colab_bundle.py

Writes colab/comp3057_bundle.zip and colab/COMP3057_plan_e.ipynb. The two large Transfermarkt tables are slimmed to
what the features can read (starting line-ups of the clubs that play in the five leagues, and those players'
appearances); every feature value is unchanged, but the slimmed files have other hashes, so Colab rebuilds the
feature table (about 2 minutes). The Dixon-Coles reference predictions are exported because the comparator cache
is keyed on library versions that differ on Colab. Nothing from the test season is added beyond what the existing
raw and processed files already contain; plan_e.py never reads it.
"""
from pathlib import Path
import io, json, sys, zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'colab'
sys.path.insert(0, str(ROOT / 'scripts'))

def main():
    import oos, plan_e, extra_data as X, comparators as C
    OUT.mkdir(exist_ok=True)
    # reference predictions (Dixon-Coles rolling) for the report
    xi = json.loads((ROOT / 'data/results/comparators_report.json').read_text(encoding='utf-8'))['selected_configs']['dc_xi']
    np.savez_compressed(plan_e.CACHE / 'reference.npz', dc_rolling=C.load_cached(f'dc_rolling_xi{xi}').mean(0))
    tuned_b = json.loads((ROOT / 'configs/tuned_specs.json').read_text(encoding='utf-8'))['B']
    files = (sorted((ROOT / 'scripts').glob('*.py')) + sorted((ROOT / 'configs').glob('*'))
             + [ROOT / 'requirements.txt', ROOT / 'data/results/comparators_report.json', plan_e.CACHE / 'reference.npz',
                oos.CACHE / f'{oos.fingerprint(tuned_b)}.npz']
             + [ROOT / 'data/processed' / f for f in ('features_v1.csv', 'context_v2.csv', 'context_v2_elo.csv')]
             + sorted((ROOT / 'data/raw/football_data_2026-10-22').glob('*'))
             + sorted((ROOT / 'data/raw/football_data_2026-10-26_extra').glob('*'))
             + sorted(X.OTHER.glob('*')) + [X.GAMES, X.VALUES, X.VALUES.parent / 'download_audit.json'])
    # slimmed Transfermarkt tables
    G = pd.read_csv(X.GAMES, usecols=['competition_id', 'home_club_id', 'away_club_id'])
    clubs = set(G[G.competition_id.isin(X.LEAGUES.values())][['home_club_id', 'away_club_id']].values.ravel())
    L = pd.read_csv(X.LINEUPS)
    L = L[(L.type == 'starting_lineup') & L.club_id.isin(clubs)]
    A = pd.read_csv(X.APPEARANCES)
    A = A[A.player_id.isin(set(L.player_id))]
    slim = {}
    for df, path in ((L, X.LINEUPS), (A, X.APPEARANCES)):
        buf = io.BytesIO()
        df.to_csv(buf, index=False, compression={'method': 'gzip', 'mtime': 0})
        slim[path.relative_to(ROOT).as_posix()] = buf.getvalue()
        print(path.name, len(df), 'rows,', len(buf.getvalue()) // 2**20, 'MB')
    with zipfile.ZipFile(OUT / 'comp3057_bundle.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.is_file() and '__pycache__' not in f.parts:
                z.write(f, f.relative_to(ROOT).as_posix())
        for name, data in slim.items():
            z.writestr(name, data)
    print('bundle', (OUT / 'comp3057_bundle.zip').stat().st_size // 2**20, 'MB')
    (OUT / 'COMP3057_plan_e.ipynb').write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding='utf-8')

def notebook():
    cells = []
    md = lambda s: cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s})
    code = lambda s: cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s})
    md('# COMP3057 plan E on Colab\n\nRuns `scripts/plan_e.py` (walk-forward only; the test season is never read) and '
       'saves the results next to the bundle in Google Drive. **Runtime > Run all**; allow Drive access when asked. '
       'A CPU runtime is enough (the networks are tiny); more CPU cores make it faster.')
    code("from google.colab import drive\ndrive.mount('/content/drive')\n"
         "import glob, os\nBUNDLE = glob.glob('/content/drive/MyDrive/**/comp3057_bundle.zip', recursive=True)\n"
         "assert BUNDLE, 'comp3057_bundle.zip not found in My Drive'\nBUNDLE = BUNDLE[0]; DRIVE_DIR = os.path.dirname(BUNDLE)\n"
         "print(BUNDLE, os.cpu_count(), 'CPU cores')")
    code("!rm -rf /content/proj && mkdir -p /content/proj && unzip -q \"$BUNDLE\" -d /content/proj\n"
         "import torch, numpy, pandas, scipy, sklearn\nprint('torch', torch.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__)")
    code("%cd /content/proj\n# a newer version of a script, saved next to the bundle as override_<name>.py, replaces the bundled one\n"
         "for f in glob.glob(os.path.join(DRIVE_DIR, 'override_*.py')):\n"
         "    target = 'scripts/' + os.path.basename(f)[len('override_'):]\n"
         "    open(target, 'w', encoding='utf-8').write(open(f, encoding='utf-8').read()); print('override', target)\n"
         "!PYTHONWARNINGS=ignore PLAN_E_WORKERS=$(nproc) python scripts/plan_e.py 2>&1 | tee data/results/plan_e.log")
    code("import shutil, time\nstamp = time.strftime('%Y%m%d-%H%M')\nout = f'/content/plan_e_results_{stamp}'\n"
         "os.makedirs(out, exist_ok=True)\nfor f in glob.glob('data/results/plan_e/*.npz'):\n"
         "    if not os.path.basename(f).startswith('features_'):\n        shutil.copy(f, out)\n"
         "for f in ('data/results/plan_e.json', 'data/results/plan_e.log'):\n    if os.path.exists(f):\n        shutil.copy(f, out)\n"
         "shutil.make_archive(out, 'zip', out)\nshutil.copy(out + '.zip', DRIVE_DIR)\n"
         "print('saved', os.path.join(DRIVE_DIR, os.path.basename(out) + '.zip'))")
    for i, c in enumerate(cells):
        c['id'] = f'cell-{i}'
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                         'language_info': {'name': 'python'}, 'colab': {'provenance': []}},
            'nbformat': 4, 'nbformat_minor': 5}

if __name__ == '__main__':
    main()
