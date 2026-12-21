"""Animated data clips for the presentation video (1920x1080, 30 fps, MP4), drawn from the saved result files only.

    .venv/Scripts/python tools/video_clips.py            all clips
    .venv/Scripts/python tools/video_clips.py 3 4        only clips 3 and 4

Writes ../2_Visualizations/animations/clipN_<name>.mp4 (needs ffmpeg on PATH). Nothing is retrained: walk-forward predictions
come from the caches (final_test.walk_forward_probs), test-season predictions from data/results/final/, the single
match from predict.py's cached ensembles.
  1 walkforward    the evaluation protocol: fit / early-stop / predict windows sliding over the seasons
  2 seasons        log loss per walk-forward season, lines drawn season by season
  3 testseason     2025/26: cumulative log-loss difference against B, drawn match by match in date order
  4 onematch       Real Madrid v Barcelona: probabilities morphing B -> modules -> E*, then the M2 score matrix
  5 drawrule       the draw rule: delta sweeps 0 -> 1; predicted-class counts and macro F1 follow
"""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
OUT = ROOT.parent / '2_Visualizations' / 'animations'
FPS = 30
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 22,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 30, 'axes.titleweight': 'bold'})
INK, MUTED = '#1b2a41', '#5b6b7f'
SHORT = {'B': 'B', 'B+M1': 'B+M1', 'B+M2': 'B+M2', 'B+M1+M2': 'B+M1+M2', 'DC': 'DC', 'E*': 'E*'}
COL = {'B': '#1f6fb2', 'B+M1': '#e07b16', 'B+M2': '#2e8b3e', 'B+M1+M2': '#6a3d9a', 'DC': '#8a8f98', 'E*': '#c0392b'}
LABEL = {'B': 'B (basic)', 'B+M1': 'B+M1', 'B+M2': 'B+M2', 'B+M1+M2': 'B+M1+M2 (complete)', 'DC': 'Dixon-Coles (in-season)', 'E*': 'E* (final)'}

def fig():
    f = plt.figure(figsize=(19.2, 10.8), dpi=100)
    f.patch.set_facecolor('white')
    return f

def save(anim, name, frames):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    anim.save(path, writer=FFMpegWriter(fps=FPS, bitrate=6000, codec='libx264', extra_args=['-pix_fmt', 'yuv420p']))
    print(f'wrote {path.relative_to(ROOT)} ({frames / FPS:.1f} s)')

ease = lambda t: 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))

def nll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))

# ---------------------------------------------------------------- 1 walk-forward protocol
def clip_walkforward():
    seasons = ['13/14', '14/15', '15/16', '16/17', '17/18', '18/19', '19/20', '20/21', '21/22', '22/23', '23/24', '24/25', '25/26']
    folds = list(range(3, 12))                                       # predicted season index: 16/17 .. 24/25
    hold, per = 20, 30                                               # frames
    steps = [('wf', v) for v in folds] + [('test', 12)]
    total = hold + per * len(steps) + 2 * hold
    f = fig(); ax = f.add_axes([0.04, 0.18, 0.92, 0.58]); ax.axis('off'); ax.set_xlim(0, len(seasons)); ax.set_ylim(0, 3)
    f.text(0.04, 0.88, 'How every model is evaluated', fontsize=40, weight='bold', color=INK)
    sub = f.text(0.04, 0.81, '', fontsize=26, color=MUTED)
    boxes = []
    for i, s in enumerate(seasons):
        b = FancyBboxPatch((i + 0.06, 1.0), 0.88, 1.0, boxstyle='round,pad=0.02', fc='#eef1f5', ec='#c5ccd6', lw=2)
        ax.add_patch(b); boxes.append(b)
        ax.text(i + 0.5, 0.6, s, ha='center', fontsize=22, color=INK)
    legend = [('fit', '#9cc3e6'), ('early-stop', '#f5c48a'), ('predict', '#2e8b3e'), ('held-out test', '#c0392b')]
    for k, (t, c) in enumerate(legend):
        f.patches.append(FancyBboxPatch((0.04 + 0.2 * k, 0.07), 0.025, 0.04, boxstyle='round,pad=0.003', fc=c, ec='none',
                                        transform=f.transFigure, figure=f))
        f.text(0.072 + 0.2 * k, 0.078, t, fontsize=24, color=INK)
    count = f.text(0.96, 0.81, '', fontsize=26, color=MUTED, ha='right')

    def draw(frame):
        k = (frame - hold) // per if frame >= hold else -1
        k = min(k, len(steps) - 1)
        for b in boxes:
            b.set_facecolor('#eef1f5'); b.set_edgecolor('#c5ccd6')
        if k < 0:
            sub.set_text('Seasons 2013/14 to 2025/26 of La Liga, 380 matches each'); count.set_text('')
            return
        kind, v = steps[k]
        for i in range(0, v - 1):
            boxes[i].set_facecolor('#9cc3e6')
        boxes[v - 1].set_facecolor('#f5c48a')
        boxes[v].set_facecolor('#c0392b' if kind == 'test' else '#2e8b3e'); boxes[v].set_edgecolor(INK)
        if kind == 'wf':
            sub.set_text(f'Walk-forward fold {k + 1} of 9: predict 20{seasons[v]} with a model that never saw it')
            count.set_text(f'{380 * (k + 1):,} out-of-sample predictions')
        else:
            sub.set_text('Design frozen, then the held-out season 2025/26 is scored exactly once')
            count.set_text('3,420 walk-forward + 380 test')
    a = FuncAnimation(f, draw, frames=total)
    save(a, 'clip1_walkforward.mp4', total); plt.close(f)

# ---------------------------------------------------------------- 2 per-season log loss
def walk_forward():
    import final_test as F
    W = F.walk_forward_probs(tabpfn=False, with_plan_e=True)
    y, fold = F.walk_forward_labels()
    P = {'B': W['B'].mean(0), 'B+M1': W['B+M1'].mean(0), 'B+M2': W['B+M2'].mean(0), 'B+M1+M2': W['B+M1+M2'].mean(0),
         'DC': W[F.DC_ROLL].mean(0), 'E*': W[F.E_STAR].mean(0)}
    return P, y, fold

def spread(ys, gap):
    """Label y positions near ys, at least `gap` apart, keeping their order."""
    order = np.argsort(ys); out = np.array(ys, float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out - (out.mean() - np.mean(ys)) * 0.5

def clip_seasons():
    P, y, fold = walk_forward()
    names = ['B', 'B+M1+M2', 'DC', 'E*']
    per = {k: np.array([nll(P[k], y)[fold == i].mean() for i in range(9)]) for k in names}
    mean = {k: per[k].mean() for k in names}
    seasons = ['16/17', '17/18', '18/19', '19/20', '20/21', '21/22', '22/23', '23/24', '24/25']
    hold, draw_n, band_n = 15, 150, 30
    total = hold + draw_n + band_n + 90
    f = fig(); ax = f.add_axes([0.07, 0.12, 0.76, 0.68])
    f.text(0.07, 0.88, 'Log loss in each walk-forward season', fontsize=38, weight='bold', color=INK)
    f.text(0.07, 0.83, 'lower is better · number = nine-season mean · B basic, B+M1+M2 complete, DC Dixon-Coles in-season, E* final', fontsize=22, color=MUTED)
    lo = min(v.min() for v in per.values()); hi = max(v.max() for v in per.values())
    ax.set_xlim(-0.3, 8.3); ax.set_ylim(lo - 0.01, hi + 0.01); ax.set_xticks(range(9), seasons); ax.set_ylabel('log loss')
    ax.grid(axis='y', alpha=0.3)
    lines = {k: ax.plot([], [], '-o', color=COL[k], lw=4, ms=9, zorder=3)[0] for k in names}
    ends = spread([per[k][-1] for k in names], (hi - lo) * 0.075)
    labels = {k: ax.text(8.45, ends[i], f'{SHORT[k]}  {mean[k]:.4f}', color=COL[k], fontsize=24, weight='bold', va='center',
                         alpha=0, clip_on=False) for i, k in enumerate(names)}
    band = [None]
    note = ax.text(5.6, lo + 0.012, '', ha='center', va='center', fontsize=26, weight='bold', color=COL['E*'], zorder=4)

    def draw(frame):
        t = np.clip((frame - hold) / draw_n, 0, 1) * 8
        n = int(np.floor(t)); r = t - n
        for k, ln in lines.items():
            xs = list(range(n + 1)); ys = list(per[k][:n + 1])
            if n < 8:
                xs.append(n + r); ys.append(per[k][n] + r * (per[k][n + 1] - per[k][n]))
            ln.set_data(xs, ys)
        a = np.clip((frame - hold - draw_n) / 15, 0, 1)
        for lab in labels.values():
            lab.set_alpha(a)
        b = np.clip((frame - hold - draw_n - 10) / band_n, 0, 1)
        if band[0] is not None:
            band[0].remove(); band[0] = None
        if b > 0:
            band[0] = ax.fill_between(range(9), per['E*'], per['B'], color=COL['E*'], alpha=0.13 * b, zorder=1, lw=0)
            note.set_alpha(b)
            note.set_text(f'shaded gap: E* below B in {(per["E*"] < per["B"]).sum()} of 9 seasons')
    a = FuncAnimation(f, draw, frames=total)
    save(a, 'clip2_seasons.mp4', total); plt.close(f)

# ---------------------------------------------------------------- 3 test season, match by match
def clip_testseason():
    import final_test as F, train_simple as ts
    rows = F.split(F.TEST)['val']
    y = np.array([ts.CLASSES.index(r['ftr']) for r in rows])
    z, e = np.load(ROOT / 'data/results/final/main_test_predictions.npz'), np.load(ROOT / 'data/results/final/plan_e_test_predictions.npz')
    P = {'B+M1+M2': z['B+M1+M2'], 'DC': z['Dixon-Coles (rolling, exploratory)'], 'E*': e['E*']}
    base = nll(z['B'], y)
    n = np.arange(1, len(y) + 1)
    cum = {k: np.cumsum(nll(p, y) - base) / n for k, p in P.items()}
    hold, draw_n = 15, 300
    total = hold + draw_n + 120
    f = fig(); ax = f.add_axes([0.07, 0.14, 0.76, 0.64])
    f.text(0.07, 0.88, 'Held-out season 2025/26, match by match', fontsize=38, weight='bold', color=INK)
    f.text(0.07, 0.83, 'running mean of log loss minus the basic system B (below 0 = better than B) · DC = Dixon-Coles in-season', fontsize=22, color=MUTED)
    ax.axhline(0, color=COL['B'], lw=3)
    ax.text(len(y) + 6, 0, 'B', color=COL['B'], fontsize=24, weight='bold', va='center', clip_on=False)
    ax.set_xlim(0, len(y)); ax.set_ylim(-0.08, 0.04); ax.set_xlabel('matches played (in date order)')
    ax.grid(axis='y', alpha=0.3)
    lines = {k: ax.plot([], [], color=COL[k], lw=4)[0] for k in P}
    dots = {k: ax.plot([], [], 'o', color=COL[k], ms=12)[0] for k in P}
    ends = spread([cum[k][-1] for k in P], 0.009)
    labels = {k: ax.text(len(y) + 6, ends[i], '', color=COL[k], fontsize=24, weight='bold', va='center', clip_on=False)
              for i, k in enumerate(P)}
    date = ax.text(0.99, 0.97, '', fontsize=24, color=MUTED, ha='right', va='top', transform=ax.transAxes)
    callout = ax.annotate('', xy=(len(y), cum['E*'][-1]), xytext=(250, -0.062), fontsize=24, color=INK, ha='center', va='center',
                          arrowprops=dict(arrowstyle='->', color=COL['E*'], lw=3, alpha=0),
                          bbox=dict(boxstyle='round,pad=0.6', fc='white', ec=COL['E*'], lw=2.5, alpha=0))
    months = {'08': 'Aug', '09': 'Sep', '10': 'Oct', '11': 'Nov', '12': 'Dec', '01': 'Jan', '02': 'Feb', '03': 'Mar', '04': 'Apr', '05': 'May'}

    def draw(frame):
        m = int(np.clip((frame - hold) / draw_n, 0, 1) * len(y))
        for k in P:
            lines[k].set_data(n[:m], cum[k][:m])
            dots[k].set_data([n[m - 1]] if m else [], [cum[k][m - 1]] if m else [])
            labels[k].set_text(f'{SHORT[k]}  {cum[k][m - 1]:+.4f}' if m else '')

        if m:
            ys = spread([cum[k][m - 1] for k in P], 0.009)
            for i, k in enumerate(P):
                labels[k].set_y(ys[i])
        if m:
            d = rows[m - 1]['date']; date.set_text(f'{months[d[5:7]]} {d[:4]}  ·  match {m}')
        a = np.clip((frame - hold - draw_n - 20) / 20, 0, 1)
        callout.set_text('H4 · E* vs B: -0.0264  [-0.0476, -0.0057]\none-sided p = 0.006, significant' if a > 0 else '')
        callout.get_bbox_patch().set_alpha(a); callout.arrow_patch.set_alpha(a); callout.set_alpha(a)
    a = FuncAnimation(f, draw, frames=total)
    save(a, 'clip3_testseason.mp4', total); plt.close(f)

# ---------------------------------------------------------------- 4 one match
def clip_onematch():
    import predict as P
    match = ('Real Madrid', 'Barcelona', '2024-10-26')
    res = {v: P.predict_match(*match, v) for v in P.VARIANTS}
    res['E*'] = P.predict_e_star(*match)
    order = ['B', 'B+M1', 'B+M2', 'B+M1+M2', 'E*']
    probs = {k: np.array([res[k]['probabilities'][c] for c in 'HDA']) for k in order}
    grid = np.array(res['B+M1+M2']['score_grid'])[:5, :5]
    per, hold = 45, 30
    morph = per * (len(order) - 1)
    zoom = 120
    total = hold + morph + hold + zoom
    f = fig()
    f.text(0.06, 0.88, 'One match: Real Madrid v Barcelona, 26 Oct 2024  (actual result 0-4)', fontsize=34, weight='bold', color=INK)
    ax = f.add_axes([0.08, 0.14, 0.5, 0.62]); ax.set_ylim(0, 0.75); ax.set_ylabel('probability'); ax.grid(axis='y', alpha=0.3)
    bars = ax.bar(range(3), probs['B'], 0.6, color=COL['B'])
    ax.set_xticks(range(3), ['home win', 'draw', 'away win'])
    vals = [ax.text(i, 0, '', ha='center', va='bottom', fontsize=26, weight='bold') for i in range(3)]
    name = f.text(0.33, 0.80, '', fontsize=30, weight='bold', ha='center')
    note = f.text(0.62, 0.70, '', fontsize=24, color=INK, va='top', linespacing=1.6)
    hax = f.add_axes([0.62, 0.12, 0.34, 0.5]); hax.set_visible(False)
    notes = {'B': 'Basic system: recent form only.', 'B+M1': 'M1 adds the fixture calendar.',
             'B+M2': 'M2 predicts a score distribution.', 'B+M1+M2': 'Complete system: both modules.',
             'E*': 'E*: adds line-up values and\naverages with Dixon-Coles.\nIt favours Madrid - a reminder\nthat upsets happen.'}

    def draw(frame):
        t = (frame - hold) / per
        if frame < hold:
            k0, k1, r = 0, 0, 0
        elif frame < hold + morph:
            k0 = int(t); k1 = min(k0 + 1, len(order) - 1); r = ease(t - k0)
        else:
            k0 = k1 = len(order) - 1; r = 0
        a, b = order[k0], order[k1]
        p = probs[a] + r * (probs[b] - probs[a])
        cur = b if r > 0.5 else a
        for i, bar in enumerate(bars):
            bar.set_height(p[i]); bar.set_color(COL[cur]); vals[i].set_position((i, p[i] + 0.01)); vals[i].set_text(f'{p[i]:.2f}')
        name.set_text(LABEL[cur]); name.set_color(COL[cur]); note.set_text(notes[cur])
        zf = frame - (hold + morph + hold)
        if zf >= 0:                                                  # back to the complete system: the matrix is its M2 head
            s0 = ease(zf / 30)
            p = probs['E*'] + s0 * (probs['B+M1+M2'] - probs['E*'])
            for i, bar in enumerate(bars):
                bar.set_height(p[i]); bar.set_color(COL['B+M1+M2']); vals[i].set_position((i, p[i] + 0.01)); vals[i].set_text(f'{p[i]:.2f}')
            name.set_text(LABEL['B+M1+M2']); name.set_color(COL['B+M1+M2'])
            hax.set_visible(True); hax.clear()
            s = ease(zf / 40)
            hax.imshow(grid, cmap='Greens', vmin=0, vmax=grid.max())
            for i in range(5):
                for j in range(5):
                    if s > 0.3:
                        hax.text(j, i, f'{grid[i, j]:.2f}', ha='center', va='center', fontsize=16,
                                 color='white' if grid[i, j] > grid.max() * 0.6 else INK, alpha=min(1, (s - 0.3) / 0.7))
            hax.set_xticks(range(5)); hax.set_yticks(range(5))
            hax.set_xlabel('Barcelona goals', fontsize=20); hax.set_ylabel('Real Madrid goals', fontsize=20)
            hax.set_title('M2 head: probability of every score', fontsize=22, color=COL['B+M2'])
            note.set_text('')
    a = FuncAnimation(f, draw, frames=total)
    save(a, 'clip4_onematch.mp4', total); plt.close(f)

# ---------------------------------------------------------------- 5 draw rule
def clip_drawrule():
    from draw_threshold import decide, macro_f1
    P, y, fold = walk_forward()
    p, sel = P['B'], fold > 0
    p, y = p[sel], y[sel]
    deltas = np.linspace(0, 1, 101)
    counts = np.array([np.bincount(decide(p, d), minlength=3) for d in deltas])
    f1 = np.array([macro_f1(decide(p, d), y) for d in deltas])
    draw_rec = np.array([(decide(p, d)[y == 1] == 1).mean() for d in deltas])
    hold, sweep = 20, 210
    total = hold + sweep + 60
    f = fig()
    f.text(0.06, 0.88, 'The draw rule: predict argmax( log P + delta * [draw] )', fontsize=36, weight='bold', color=INK)
    f.text(0.06, 0.82, 'basic system B, walk-forward seasons 2-9 (3,040 matches)', fontsize=24, color=MUTED)
    ax = f.add_axes([0.06, 0.14, 0.38, 0.6]); ax.set_ylim(0, counts.max() * 1.15); ax.set_ylabel('matches predicted as')
    bars = ax.bar(range(3), counts[0], 0.6, color=['#1f6fb2', '#2e8b3e', '#e07b16'])
    ax.set_xticks(range(3), ['home win', 'draw', 'away win'])
    vals = [ax.text(i, 0, '', ha='center', va='bottom', fontsize=24, weight='bold') for i in range(3)]
    bx = f.add_axes([0.54, 0.14, 0.42, 0.6]); bx.set_xlim(0, 1); bx.set_ylim(0, max(f1.max(), draw_rec.max()) * 1.15)
    bx.set_xlabel('delta'); bx.grid(alpha=0.3)
    lf, = bx.plot([], [], color=INK, lw=4, label='macro F1'); lr, = bx.plot([], [], color='#2e8b3e', lw=4, label='draw recall')
    bx.axvline(0.4, color=COL['E*'], ls='--', lw=2); bx.text(0.41, bx.get_ylim()[1] * 0.95, 'chosen delta 0.4', color=COL['E*'], fontsize=20)
    bx.legend(loc='lower right', frameon=False, fontsize=22)
    dtext = f.text(0.54, 0.77, '', fontsize=28, weight='bold', color=INK)

    def draw(frame):
        i = int(np.clip((frame - hold) / sweep, 0, 1) * (len(deltas) - 1))
        for k, bar in enumerate(bars):
            bar.set_height(counts[i, k]); vals[k].set_position((k, counts[i, k] + 20)); vals[k].set_text(str(counts[i, k]))
        lf.set_data(deltas[:i + 1], f1[:i + 1]); lr.set_data(deltas[:i + 1], draw_rec[:i + 1])
        dtext.set_text(f'delta = {deltas[i]:.2f}   macro F1 {f1[i]:.3f}   draw recall {draw_rec[i]:.2f}')
    a = FuncAnimation(f, draw, frames=total)
    save(a, 'clip5_drawrule.mp4', total); plt.close(f)

CLIPS = {1: clip_walkforward, 2: clip_seasons, 3: clip_testseason, 4: clip_onematch, 5: clip_drawrule}

if __name__ == '__main__':
    import torch
    torch.set_num_threads(4)
    for k in ([int(a) for a in sys.argv[1:]] or CLIPS):
        CLIPS[k]()
