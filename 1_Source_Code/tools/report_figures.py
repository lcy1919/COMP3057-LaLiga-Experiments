"""Figures and the results table for the project report, from the saved result files (nothing is retrained except
the cached single-match ensembles of predict.py).

    .venv/Scripts/python tools/report_figures.py

Writes ../3_Project_Report/figures/*.png and ../3_Project_Report/numbers.json (every number quoted in the report's main table).
If data/results/final/main_test.json exists, the table also carries the test-season columns.
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
RES, OUT = ROOT / 'data' / 'results', ROOT.parent / '3_Project_Report' / 'figures'
load = lambda p: json.loads((RES / p).read_text(encoding='utf-8'))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9})
MAIN = ['B', 'B+M1', 'B+M2', 'B+M1+M2']
PRIME = ["B'", "B'+M1", "B'+M2", "B'+M1+M2"]

def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches='tight')
    plt.close(fig)

def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis('off')
    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3', fc=color, ec='0.25', lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=8)
    def arrow(x0, y0, x1, y1):
        ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='->', lw=0.9, color='0.2'))
    box(1, 22, 16, 9, '16 form features\n(last 5, venue 5,\nSegunda, promoted)', '#e8eef7')
    box(21, 22, 15, 9, 'MLP trunk\n16-64-32, ReLU,\ndropout', '#cfdcf0')
    box(40, 22, 11, 9, 'hidden\n$h_B$ (32)', '#cfdcf0')
    box(56, 22, 20, 9, 'fusion\n$h = h_B + g \\odot c$', '#f6e3c5')
    box(82, 26.5, 17, 7.5, 'B: softmax\nP(H), P(D), P(A)', '#cfdcf0')
    box(82, 13, 17, 10.5, 'M2: $\\lambda_{home}, \\lambda_{away}$\nscore matrix $\\times\\,\\tau_\\rho$\n$\\rightarrow$ P(H), P(D), P(A)', '#d9ecd3')
    box(1, 3, 16, 12, 'M1 inputs, per team:\nrest days, matches in\n7/14 days, previous\ncompetition, mask', '#f6e3c5')
    box(21, 5, 15, 8, 'shared encoder $\\phi$\n14-16-16', '#f6e3c5')
    box(40, 5, 11, 8, 'context\n$c$ (32) $\\times\\,m$', '#f6e3c5')
    box(56, 5, 20, 8, 'gate\n$g = \\sigma(W[h_B; c] + b)$', '#f6e3c5')
    for a in ((17.5, 26.5, 20.5, 26.5), (36.5, 26.5, 39.5, 26.5), (51.5, 26.5, 55.5, 26.5), (76.5, 28, 81.5, 30),
              (76.5, 25, 81.5, 19), (17.5, 9, 20.5, 9), (36.5, 9, 39.5, 9), (51.5, 9, 55.5, 9), (66, 13.5, 66, 21.5),
              (47, 21.5, 58, 13.5)):
        arrow(*a)
    save(fig, 'fig1_architecture.png')

def contributions():
    c, p = load('comparators_report.json'), load('plan_c.json')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.9), sharex=True)
    panels = (("(a) modules on B (preregistered)", [(k, c['models'][k]['vs_B_all_9_folds']['fold_t']) for k in MAIN[1:]]),
              ("(b) modules on B' = B + Elo (exploratory)", [(k, p['models'][k]["vs B'"]['log_loss']['fold_t']) for k in PRIME[1:]]))
    for ax, (title, rows) in zip(axes, panels):
        for i, (k, t) in enumerate(rows):
            ax.plot(t['ci95'], [i, i], color='C0', lw=2)
            ax.plot(t['mean'], i, 'o', color='C0', ms=4)
            ax.text(0.0125, i, f"{t['folds_below_zero']}/9", va='center', fontsize=8)
        ax.axvline(0, color='k', lw=0.7)
        ax.set_yticks(range(len(rows)), [k for k, _ in rows]); ax.set_ylim(len(rows) - 0.5, -0.5); ax.set_xlim(-0.0125, 0.0155)
        ax.set_title(title, fontsize=9); ax.set_xlabel('log loss minus the basic network (95% interval over seasons)')
    fig.tight_layout()
    save(fig, 'fig2_module_contributions.png')

def models_and_example():
    """(a) every model's walk-forward log loss; (b, c) one match through the four variants and the M2 score matrix."""
    import predict as P
    c, p = load('comparators_report.json'), load('plan_c.json')
    ll = {k: m['all_9_folds']['log_loss'] for k, m in c['models'].items() if 'rolling' not in k}
    ll.update({k: p['models'][k]['all_9_folds']['log_loss'] for k in ("B'", "B'+M2")})
    ll.update({k: v['log_loss_9'] for k, v in ((k, final_system_row(q)) for k, q in final_system_probs().items())})
    order = sorted(ll, key=ll.get)
    res = {v: P.predict_match('Real Madrid', 'Barcelona', '2024-10-26', v) for v in MAIN}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={'width_ratios': [1.25, 1.3, 0.95]})
    ax = axes[0]
    ax.barh(range(len(order)), [ll[k] for k in order],
            color=['C0' if k in MAIN else '#c0392b' if k in ('E*', "N: B'+M2 +V+P+L") else '#5aa469' if k.startswith("B'")
                   else '0.65' for k in order])
    short = {'Elo encoder (B + Elo via M1)': 'Elo encoder', 'Elo + logistic regression': 'Elo + LR', 'Dixon-Coles (frozen)': 'Dixon-Coles',
             'XGBoost (16-d + schedule)': 'XGBoost + sched.', 'XGBoost (16-d)': 'XGBoost',
             'Dixon-Coles (rolling, exploratory)': 'Dixon-Coles (rolling)', "N: B'+M2 +V+P+L": "N = B'+M2 +V+P+L", 'E*': 'E* (final)'}
    ax.set_yticks(range(len(order)), [short.get(k, k) for k in order], fontsize=7)
    ax.invert_yaxis(); ax.set_xlim(0.975, 1.03); ax.set_xlabel('log loss, 9 seasons'); ax.set_title('(a)', fontsize=9)
    ax = axes[1]
    for i, (v, r) in enumerate(res.items()):
        ax.bar(np.arange(3) + (i - 1.5) * 0.2, list(r['probabilities'].values()), 0.2, label=v)
    ax.set_xticks(range(3), ['home win', 'draw', 'away win']); ax.set_ylabel('probability'); ax.set_ylim(0, 0.56)
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc='upper center'); ax.set_title('(b)', fontsize=9)
    ax = axes[2]
    g = np.array(res['B+M1+M2']['score_grid'])[:5, :5]
    ax.imshow(g, cmap='Blues')
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{g[i, j]:.2f}', ha='center', va='center', fontsize=6.5, color='white' if g[i, j] > g.max() / 2 else 'black')
    ax.set_xlabel('Barcelona goals'); ax.set_ylabel('Real Madrid goals'); ax.set_title('(c)', fontsize=9)
    fig.tight_layout()
    save(fig, 'fig3_models_and_example.png')
    return {v: r['probabilities'] for v, r in res.items()} | {'expected_goals': res['B+M1+M2']['expected_goals']}

def test_reports():
    """{model: evaluate() entry} on the test season 2025/26, or {} before final_test.py --final has run."""
    out = {}
    for f in ('main_test.json', 'plan_e_test.json'):
        p = RES / 'final' / f
        if p.exists():
            out.update(json.loads(p.read_text(encoding='utf-8'))['models'])
    return out

def confusion():
    """Confusion matrices of B, the complete system and (once scored) E*: on the test season 2025/26 if it has been
    scored, otherwise on 2024/25 from the dry run."""
    t = test_reports()
    d, season = (t, '2025/26') if 'B' in t else (load('final_dryrun/dry_run.json')['models'], '2024/25')
    panels = [('B', 'argmax'), ('B', 'draw_rule'), ('B+M1+M2', 'draw_rule')]
    panels.append(('E*', 'draw_rule') if 'E*' in d else ('B+M1+M2', 'argmax'))
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.95))
    for ax, (k, mode) in zip(axes, panels):
        cm = np.array(d[k][mode]['confusion_true_rows_HDA'])
        ax.imshow(cm, cmap='Blues')
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=8, color='white' if cm[i, j] > cm.max() / 2 else 'black')
        ax.set_xticks(range(3), 'HDA'); ax.set_yticks(range(3), 'HDA'); ax.set_xlabel('predicted')
        ax.set_title(f"{k}, {'highest probability' if mode == 'argmax' else 'draw rule'}", fontsize=8.5)
    axes[0].set_ylabel('true')
    fig.suptitle(f'season {season}', fontsize=8.5, y=1.02)
    fig.tight_layout()
    save(fig, 'fig4_confusion.png')

def test_season_summary():
    """Numbers the report quotes from the test season: per-class recall, the two halves of the season, the
    preregistered subsets (congestion, close matches), Brier score, H1-H4 and the most confident mistakes."""
    t = test_reports()
    if 'B' not in t:
        return {}
    out = {'models': {k: {'log_loss': e['log_loss'], 'brier': e['brier'], 'accuracy': e['argmax']['accuracy'],
                          'macro_f1_argmax': e['argmax']['macro_f1'], 'recall_argmax': e['argmax']['recall'],
                          'macro_f1_rule': e.get('draw_rule', e['argmax'])['macro_f1'],
                          'recall_rule': e.get('draw_rule', e['argmax'])['recall'],
                          'by_subset_log_loss': e['by_subset_log_loss']} for k, e in t.items()}}
    main = json.loads((RES / 'final' / 'main_test.json').read_text(encoding='utf-8'))
    out['hypotheses'] = {h: v for h, v in main['hypotheses'].items() if h.startswith('H')}
    out['subset_sizes'], out['error_examples_complete_system'] = main['subset_sizes'], main.get('error_examples', [])
    pe = RES / 'final' / 'plan_e_test.json'
    if pe.exists():
        e = json.loads(pe.read_text(encoding='utf-8'))
        out['H4'], out['fixed_comparisons_plan_e'] = e['H4'], e['fixed_comparisons_log_loss']
        out['error_examples_e_star'] = e.get('error_examples', [])
    return out

def training_curves():
    t = load('analysis_phase5.json')['training']
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.75), sharey=True)
    for ax, k in zip(axes, MAIN):
        for c in t[k]['fold_2024_25']:
            ax.plot(range(1, len(c['fit']) + 1), c['fit'], color='C0', alpha=.55, lw=0.9)
            ax.plot(range(1, len(c['stop']) + 1), c['stop'], color='C1', alpha=.55, lw=0.9)
        ax.set_title(k, fontsize=9); ax.set_xlabel('epoch'); ax.set_ylim(0.96, 1.06)
    axes[0].set_ylabel('H/D/A log loss')
    axes[0].plot([], [], color='C0', label='fit seasons'); axes[0].plot([], [], color='C1', label='early-stop season')
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, 'fig5_training_curves.png')

def final_system_probs():
    """Walk-forward ensemble probabilities (3420, 3) of Dixon-Coles (rolling), N and E* (addenda 4-5)."""
    import final_test as F
    W = F.walk_forward_probs(tabpfn=False, with_plan_e=True)
    return {k: W[k].mean(0) for k in (F.DC_ROLL, F.N_NAME, F.E_STAR)}

def final_system_row(p):
    """The table's walk-forward and 2024/25 columns for one model's probabilities, computed as comparators_report does."""
    from comparators_report import labels, delta_rule
    from comparators import nll
    y, fold = labels()
    conf, r = fold == fold.max(), delta_rule(p, y, fold)['folds_2_9_sequential']
    hit = p.argmax(1) == y
    return {'log_loss_9': float(nll(p, y).mean()), 'accuracy_9': float(hit.mean()), 'macro_f1_rule_2_9': r['macro_f1'],
            'draw_recall_rule_2_9': r['recall']['D'], 'log_loss_2024_25': float(nll(p, y)[conf].mean()),
            'accuracy_2024_25': float(hit[conf].mean())}

def table():
    """Rows of the main results table: walk-forward (9 seasons), the 2024/25 season, and the test season if scored."""
    c, p, a = load('comparators_report.json'), load('plan_c.json'), load('analysis_phase5.json')
    test = RES / 'final' / 'main_test.json'
    t = json.loads(test.read_text(encoding='utf-8'))['models'] if test.exists() else {}
    rows = {}
    for src, names in ((c, MAIN + ['XGBoost (16-d)', 'TabPFN v2', 'Elo + logistic regression', 'Dixon-Coles (frozen)']),
                       (p, ["B'", "B'+M2"])):
        for k in names:
            m, r = src['models'][k], src['models'][k]['draw_rule']
            rows[k] = {'log_loss_9': m['all_9_folds']['log_loss'], 'accuracy_9': m['all_9_folds']['accuracy'],
                       'macro_f1_rule_2_9': r['folds_2_9_sequential']['macro_f1'], 'draw_recall_rule_2_9': r['folds_2_9_sequential']['recall']['D'],
                       'log_loss_2024_25': m['confirmation_2024_25']['log_loss'], 'accuracy_2024_25': m['confirmation_2024_25']['accuracy']}
    for k, pr in final_system_probs().items():                       # addenda 4-5: computed from the reference run
        rows[k] = final_system_row(pr)
    for k in ('Majority', 'Frequency'):
        s = a['models'][k]['all_9_argmax']
        rows[k] = {'accuracy_9': s['accuracy'], 'macro_f1_argmax_9': s['macro_f1'], 'draw_recall': s['recall']['D']}
    pe = RES / 'final' / 'plan_e_test.json'
    if pe.exists():
        t = {**t, **json.loads(pe.read_text(encoding='utf-8'))['models']}
    for k, e in t.items():
        if k in rows:
            rows[k].update({'log_loss_test': e['log_loss'], 'accuracy_test': e['argmax']['accuracy'],
                            'macro_f1_rule_test': e.get('draw_rule', e['argmax'])['macro_f1']})
    rows['_recall_argmax_9'] = {k: a['models'][k]['all_9_argmax']['recall'] for k in ('B', 'B+M1+M2')}
    rows['_recall_rule_2_9'] = {k: a['models'][k]['folds_2_9_sequential_delta']['recall'] for k in ('B', 'B+M1+M2')}
    return rows

if __name__ == '__main__':
    if sys.argv[1:] == ['architecture']:
        sys.exit(architecture())
    architecture(); contributions(); confusion(); training_curves()
    numbers = {'table': table(), 'example': models_and_example(), 'test_season': test_season_summary()}
    (OUT.parent / 'numbers.json').write_text(json.dumps(numbers, indent=1), encoding='utf-8')
    print(json.dumps(numbers, indent=1))
