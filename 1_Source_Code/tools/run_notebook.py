"""Execute a notebook's code cells in order and store their text output and matplotlib figures in the file.

A minimal stand-in for `jupyter nbconvert --execute` that needs nothing beyond the project environment
(requirements.txt has no Jupyter). Run it from the project root:

    .venv/Scripts/python tools/run_notebook.py COMP3057_demo.ipynb

Only printed text and matplotlib figures are captured (the notebook is written to use just those). With Jupyter
installed, opening the notebook and choosing "Run All" gives the same result.
"""
import base64, contextlib, io, json, sys, traceback
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run(path):
    nb = json.loads(Path(path).read_text(encoding='utf-8'))
    env, count = {'__name__': '__main__'}, 0
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        count += 1
        out, failed = io.StringIO(), None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                exec(compile(''.join(cell['source']), f'<cell {count}>', 'exec'), env)
            except SystemExit as e:                                   # a script guard refusing to run
                print(e)
            except Exception:
                failed = traceback.format_exc()
        cell['execution_count'], cell['outputs'] = count, []
        if out.getvalue():
            cell['outputs'].append({'output_type': 'stream', 'name': 'stdout', 'text': out.getvalue().splitlines(keepends=True)})
        for num in plt.get_fignums():
            buf = io.BytesIO()
            plt.figure(num).savefig(buf, format='png', dpi=110, bbox_inches='tight')
            cell['outputs'].append({'output_type': 'display_data', 'metadata': {},
                                    'data': {'image/png': base64.b64encode(buf.getvalue()).decode(), 'text/plain': ['<Figure>']}})
        plt.close('all')
        if failed:
            sys.exit(f'cell {count} failed:\n{failed}')
        print(f'cell {count} ok', flush=True)
    Path(path).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')

if __name__ == '__main__':
    run(sys.argv[1])
