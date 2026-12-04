"""Figures for the CAHSR evaluation paper.

Every number is read from the result zips in ../results, so the figures can be rebuilt after any change:
    python make_figures.py
Writes fig2 to fig7 as PNG (300 dpi) and PDF next to this script. Figure 1, the method diagram, is in the paper draft.
"""
import io, os, zipfile
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
PLAIN = os.environ.get('PLAIN') == '1'   # PLAIN=1: no headline or note inside the image, for journals that put these in the caption
OUTDIR = os.path.join(HERE, 'plain') if PLAIN else HERE
os.makedirs(OUTDIR, exist_ok=True)
RES = os.path.join(HERE, '..', 'results')

# Reference palette, light mode, first three categorical slots (validated for all pairs) plus text inks.
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#ffffff'
SEQ = ['#ffffff', '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
COLOR = {'Flat': BLUE, 'CAHSR': ORANGE, 'Hierarchical': AQUA}
MARKER = {'Flat': 'o', 'CAHSR': 's', 'Hierarchical': '^'}     # shapes keep series apart in greyscale print

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
                     'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE})
CLASSES = ['bacterial_leaf_blight', 'brown_spot', 'healthy', 'leaf_blast', 'leaf_scald', 'narrow_brown_spot']
NICE = {'bacterial_leaf_blight': 'Bacterial leaf blight', 'brown_spot': 'Brown spot', 'healthy': 'Healthy',
        'leaf_blast': 'Leaf blast', 'leaf_scald': 'Leaf scald', 'narrow_brown_spot': 'Narrow brown spot'}


def zread(name, member):
    with zipfile.ZipFile(os.path.join(RES, name)) as z:
        return pd.read_csv(io.BytesIO(z.read(member)))


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUTDIR, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def grid_x(ax):
    ax.grid(axis='x', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def grid_y(ax):
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


ca_dev = zread('cahsr_ca_results_for_review (1).zip', 'ca_predictions_dev.csv')
cd_dev = zread('cahsr_dino_results_for_review.zip', 'cd_predictions_dev.csv')
h_dev = {s: zread(f'h2h_seed{s}_results_for_review.zip', 'h2h_predictions_dev.csv') for s in (1, 2)}
h_hold = {s: zread(f'h2h_seed{s}_results_for_review.zip', 'h2h_predictions_hold.csv') for s in (1, 2)}
for s in (1, 2):
    assert (h_dev[s].file == h_dev[1].file).all() and len(h_dev[s]) == 3730 and len(h_hold[s]) == 810
err = lambda d, col: int((d[col] != d.label).sum())


# Fig 2. Dataset composition by class and source
def fig_dataset():
    d = pd.concat([ca_dev, zread('cahsr_ca_results_for_review (1).zip', 'ca_predictions_hold.csv')])
    assert len(d) == 4540
    t = pd.crosstab(d.label, d.source).reindex(index=CLASSES[::-1], columns=['named', 'r6k', 'DSC', 'rls'], fill_value=0)
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    left = np.zeros(len(t))
    for col, c in zip(t.columns, [BLUE, ORANGE, AQUA, YELLOW]):
        ax.barh([NICE[i] for i in t.index], t[col], left=left, color=c, height=0.62, edgecolor=SURFACE, linewidth=1, label=col)
        left += t[col].values
    for i, v in enumerate(left):
        ax.text(v + 12, i, f'{int(v):,}', va='center', fontsize=8, color=INK2)
    ax.set_xlabel('Images')
    ax.set_xlim(0, left.max() * 1.1)
    grid_x(ax)
    ax.legend(title='Source', ncol=2, loc='lower right', fontsize=8, title_fontsize=8)
    if not PLAIN:
        ax.set_title('Three classes come almost entirely from one source', loc='left')
    save(fig, 'fig2_dataset_composition')


# Fig 3. Run-to-run variation in development errors
def fig_variation():
    runs = {'Flat': [('Run A', err(ca_dev, 'flat'), False), ('Seed 1', err(h_dev[1], 'flat'), True), ('Seed 2', err(h_dev[2], 'flat'), True)],
            'Hierarchical': [('Run A', err(ca_dev, 'hier'), False), ('Run C', err(cd_dev, 'base'), False), ('Seed 1', err(h_dev[1], 'base'), True), ('Seed 2', err(h_dev[2], 'base'), True)],
            'CAHSR': [('Run C', err(cd_dev, 'cahsr'), False), ('Seed 1', err(h_dev[1], 'cahsr'), True), ('Seed 2', err(h_dev[2], 'cahsr'), True)]}
    assert [v for _, v, _ in runs['Flat']] == [174, 153, 131] and [v for _, v, _ in runs['CAHSR']] == [175, 150, 162]
    OFFSET = {('Hierarchical', 'Seed 1'): (-6, -12, 'right'), ('Hierarchical', 'Run A'): (0, 12, 'center'), ('Hierarchical', 'Seed 2'): (6, -12, 'left')}
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    order = ['Flat', 'Hierarchical', 'CAHSR']
    for y, m in enumerate(order):
        vals = [v for _, v, _ in runs[m]]
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, linewidth=3, solid_capstyle='round', zorder=1)
        for name, v, flips in runs[m]:
            ax.scatter(v, y, s=60, marker=MARKER[m], color=COLOR[m] if flips else SURFACE, edgecolor=COLOR[m], linewidth=1.5, zorder=3)
            dx, dy, ha = OFFSET.get((m, name), (0, 9, 'center'))
            ax.annotate(name, (v, y), xytext=(dx, dy if dy else 12), textcoords='offset points', ha=ha, va='center', fontsize=7.5, color=INK2)
    ax.set_yticks(range(3), ['Flat ResNeXt-50', 'Hierarchical base', 'CAHSR'])
    ax.set_ylim(-0.6, 2.7)
    ax.invert_yaxis()
    ax.set_xlabel('Development errors (of 3,730), lower is better')
    grid_x(ax)
    ax.legend(handles=[Line2D([], [], marker='o', linestyle='', markerfacecolor=INK2, markeredgecolor=INK2, label='Flipped test images averaged'),
                       Line2D([], [], marker='o', linestyle='', markerfacecolor=SURFACE, markeredgecolor=INK2, label='Single view')],
              loc='lower right', bbox_to_anchor=(1, 1.0), ncol=2, fontsize=8)
    if not PLAIN:
        ax.set_title('The same recipe varies by about 40 errors between runs', loc='left', pad=22)
    save(fig, 'fig3_run_variation')


# Fig 4. Same-seed head-to-head: development and hold-out
def fig_head_to_head():
    cols = {'Flat': 'flat', 'Hierarchical': 'base', 'CAHSR': 'cahsr'}
    dev = {m: [err(h_dev[s], c) for s in (1, 2)] for m, c in cols.items()}
    hold = {m: [np.mean([(h_hold[s][f'{c}_m{k}'] != h_hold[s].label).sum() for k in range(3)]) for s in (1, 2)] for m, c in cols.items()}
    assert np.isclose(np.mean(hold['Flat']), 39.5) and np.isclose(np.mean(hold['CAHSR']), 38.3333, atol=1e-3)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw={'wspace': 0.35})
    for ax, data, label in ((axes[0], dev, 'Development errors (of 3,730)'), (axes[1], hold, 'Mean hold-out errors (of 810)')):
        for i, m in enumerate(['Flat', 'Hierarchical', 'CAHSR']):
            x = np.array([0, 1]) + (i - 1) * 0.18
            ax.scatter(x, data[m], s=48, marker=MARKER[m], color=COLOR[m], edgecolor=SURFACE, linewidth=1, zorder=3, label=m)
        ax.set_xticks([0, 1], ['Seed 1', 'Seed 2'])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel(label)
        grid_y(ax)
    axes[0].legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8)
    if not PLAIN:
        fig.suptitle('CAHSR did not beat the flat baseline across seeds', x=0.02, ha='left', y=1.08, fontsize=10)
    save(fig, 'fig4_head_to_head')


# Fig 5. Confusion matrices, development images, both seeds pooled
def fig_confusion():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={'wspace': 0.08})
    labels = ['BLB', 'Brown\nspot', 'Healthy', 'Leaf\nblast', 'Leaf\nscald', 'Narrow\nbrown spot']
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('seq', SEQ)
    for ax, (m, c) in zip(axes, [('Flat', 'flat'), ('CAHSR', 'cahsr')]):
        cm = sum(pd.crosstab(pd.Categorical(h_dev[s].label, CLASSES), pd.Categorical(h_dev[s][c], CLASSES), dropna=False).values for s in (1, 2))
        rate = cm / cm.sum(1, keepdims=True)
        ax.imshow(rate, cmap=cmap, vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                if cm[i, j]:
                    ax.text(j, i, f'{cm[i, j]}', ha='center', va='center', fontsize=7.5, color=SURFACE if rate[i, j] > 0.55 else INK)
        ax.set_xticks(range(6), labels, fontsize=7)
        ax.set_yticks(range(6), labels if m == 'Flat' else [''] * 6, fontsize=7)
        ax.set_xlabel('Predicted')
        if m == 'Flat': ax.set_ylabel('True')
        ax.set_title(f'{m}: {int(cm.sum() - np.trace(cm))} errors over 2 seeds', loc='left', fontsize=9)
        for s in ax.spines.values(): s.set_visible(False)
        ax.tick_params(length=0)
    if not PLAIN:
        fig.suptitle('Both methods confuse the same three diseases', x=0.02, ha='left', y=1.02, fontsize=10)
    if not PLAIN:
        fig.text(0.02, -0.06, 'Counts summed over seeds 1 and 2 (7,460 predictions each). Shading is the share of each true class. BLB = bacterial leaf blight.', fontsize=7.5, color=INK2)
    save(fig, 'fig5_confusion')


# Fig 6. Accuracy of accepted answers by share accepted: hold-out vs Paddy Doctor
def fig_risk_coverage():
    hold = zread('rice_reliability_final_results_for_review.zip', 'final_holdout_predictions.csv')
    pad = zread('rice_reliability_final_results_for_review.zip', 'final_paddy_predictions.csv')
    pmap = {'normal': 'healthy', 'blast': 'leaf_blast', 'brown_spot': 'brown_spot', 'bacterial_leaf_blight': 'bacterial_leaf_blight'}
    pad = pad[pad.label.isin(pmap)].copy(); pad['label'] = pad.label.map(pmap)
    assert len(hold) == 810 and len(pad) == 4851
    grid = np.linspace(0.05, 1.0, 96)
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for d, name, c, mk in ((hold, 'Hold-out (810 images)', BLUE, 'o'), (pad, 'Paddy Doctor shared diseases (4,851)', ORANGE, 's')):
        curves, ops = [], []
        for k in range(3):
            ok = (d[f'pred_f{k}'] == d.label).values[np.argsort(-d[f'max_prob_f{k}'].values, kind='stable')]
            curves.append([ok[:max(1, int(round(g * len(ok))))].mean() for g in grid])
            acc = d[f'set_size_f{k}'] == 1
            ops.append((acc.sum(), ((d[f'pred_f{k}'] == d.label) & acc).sum(), len(d)))
        ax.plot(grid * 100, 100 * np.mean(curves, 0), color=c, linewidth=2, label=name)
        op = (sum(o[0] for o in ops) / sum(o[2] for o in ops), sum(o[1] for o in ops) / sum(o[0] for o in ops))     # pooled over models
        ax.scatter(op[0] * 100, op[1] * 100, s=55, marker=mk, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=4)
        ax.annotate(f'Referral rule: {op[0] * 100:.1f}% accepted,\n{op[1] * 100:.1f}% correct', (op[0] * 100, op[1] * 100),
                    xytext=(-10, -30) if c == BLUE else (10, -30), ha='right' if c == BLUE else 'left', textcoords='offset points', fontsize=7.5, color=INK2)
    ax.axhline(99, color=INK2, linewidth=0.6)
    ax.text(2, 95.2, 'Hold-out pass mark, 99%', fontsize=7.5, color=INK2)
    ax.set_xlim(0, 101); ax.set_ylim(0, 102)
    ax.set_xlabel('Share of images accepted, most confident first (%)')
    ax.set_ylabel('Accuracy of accepted answers (%)')
    grid_y(ax)
    ax.legend(loc='center right', fontsize=8)
    if not PLAIN:
        ax.set_title('Confidence ranks hold-out images well, but not new data', loc='left')
    if not PLAIN:
        fig.text(0.02, -0.09, 'Curves: mean of three fold models. Markers: the conformal referral rule at alpha = 0.01, answers pooled over the three models.', fontsize=7.5, color=INK2)
    save(fig, 'fig6_risk_coverage')


# Fig 7. New source: trained on `named`, tested on `r6k`
def fig_new_source():
    z = os.path.join(RES, 'fresh_dino_results_for_review.zip')
    r = zread('fresh_dino_results_for_review.zip', 'fresh_predictions_new_source.csv') if os.path.exists(z) \
        else pd.read_csv(os.path.join(HERE, 'data', 'fresh_predictions_new_source.csv'))   # copy kept here because the zip was removed
    assert len(r) == 1711
    shared = ['bacterial_leaf_blight', 'brown_spot', 'leaf_blast']
    models = [('resnext', 'ResNeXt-50', BLUE, None), ('finetuned', 'DINOv2 fine-tuned', AQUA, None)]
    groups = shared + ['all']
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    w = 0.34
    for i, (col, name, c, _) in enumerate(models):
        vals = [100 * (r[r.label == g][col] == g).mean() for g in shared] + [100 * (r[col] == r.label).mean()]
        x = np.arange(len(groups)) + (i - 0.5) * (w + 0.03)
        ax.bar(x, vals, width=w, color=c, label=name, edgecolor=SURFACE, linewidth=1)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 1.5, f'{v:.0f}%', ha='center', fontsize=7.5, color=INK2)
    ax.axhline(100 / 3, color=INK2, linewidth=0.6)
    ax.set_xticks(range(len(groups)), ['Bacterial\nleaf blight', 'Brown spot', 'Leaf blast', 'All 1,711\nimages'])
    ax.set_ylim(0, 105)
    ax.set_ylabel('Accuracy on r6k (%)')
    grid_y(ax)
    handles, names = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK2, linewidth=0.6)); names.append('Chance, 3 classes')
    ax.legend(handles, names, loc='upper left', ncol=3, fontsize=8)
    if not PLAIN:
        ax.set_title('Both models lose much of their accuracy on an unseen source', loc='left')
    if not PLAIN:
        fig.text(0.02, -0.11, 'One training run per model, on named images only. Best-epoch validation accuracy on named was about 98% and 97%.', fontsize=7.5, color=INK2)
    save(fig, 'fig7_new_source')



# ---------- five-seed versions for the revised chapter ----------
r_dev = {s: zread(f'rev_seed{s}_results_for_review.zip', 'rev_predictions_dev.csv') for s in (3, 4, 5)}
r_hold = {s: zread(f'rev_seed{s}_results_for_review.zip', 'rev_predictions_hold.csv') for s in (3, 4, 5)}
DEV5 = {**h_dev, **r_dev}; HOLD5 = {**h_hold, **r_hold}
for s in DEV5:
    assert (DEV5[s].file == h_dev[1].file).all() and (HOLD5[s].file == h_hold[1].file).all()
BLEND_COLOR, BLEND_MARKER = INK2, 'D'


def fig_variation5():
    runs = {'Flat': [(err(ca_dev, 'flat'), False)] + [(err(DEV5[s], 'flat'), True) for s in range(1, 6)],
            'Hierarchical': [(err(ca_dev, 'hier'), False), (err(cd_dev, 'base'), False)] + [(err(DEV5[s], 'base'), True) for s in range(1, 6)],
            'CAHSR': [(err(cd_dev, 'cahsr'), False)] + [(err(DEV5[s], 'cahsr'), True) for s in range(1, 6)]}
    assert [v for v, f in runs['Flat'] if f] == [153, 131, 171, 156, 174]
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    for y, m in enumerate(['Flat', 'Hierarchical', 'CAHSR']):
        vals = [v for v, _ in runs[m]]
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, linewidth=3, solid_capstyle='round', zorder=1)
        for v, flips in runs[m]:
            ax.scatter(v, y if flips else y + 0.22, s=55, marker=MARKER[m], color=COLOR[m] if flips else SURFACE, edgecolor=COLOR[m], linewidth=1.5, zorder=3, alpha=0.9)
    ax.set_yticks(range(3), ['Flat ResNeXt-50', 'Hierarchical base', 'CAHSR'])
    ax.set_ylim(-0.6, 2.6); ax.invert_yaxis()
    ax.set_xlabel('Development errors (of 3,730), lower is better')
    grid_x(ax)
    ax.legend(handles=[Line2D([], [], marker='o', linestyle='', markerfacecolor=INK2, markeredgecolor=INK2, label='Seeds 1-5, flipped test images averaged'),
                       Line2D([], [], marker='o', linestyle='', markerfacecolor=SURFACE, markeredgecolor=INK2, label='Earlier single-view runs')],
              loc='lower right', bbox_to_anchor=(1, 1.0), ncol=2, fontsize=8)
    if not PLAIN:
        ax.set_title('Run-to-run variation across five seeds', loc='left', pad=22)
    save(fig, 'fig4_run_variation_5seeds')


def fig_head_to_head5():
    arms = [('Flat', 'flat', COLOR['Flat'], MARKER['Flat']), ('Hierarchical', 'base', COLOR['Hierarchical'], MARKER['Hierarchical']),
            ('CAHSR', 'cahsr', COLOR['CAHSR'], MARKER['CAHSR']), ('Blend (compute-matched)', 'blend', BLEND_COLOR, BLEND_MARKER)]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), gridspec_kw={'wspace': 0.3})
    for ax, split, label in ((axes[0], 'dev', 'Development errors (of 3,730)'), (axes[1], 'hold', 'Mean hold-out errors (of 810)')):
        for i, (name, col, c, mk) in enumerate(arms):
            seeds = [s for s in range(1, 6) if col in DEV5[s].columns]
            vals = [err(DEV5[s], col) if split == 'dev' else np.mean([(HOLD5[s][f'{col}_m{k}'] != HOLD5[s].label).sum() for k in range(3)]) for s in seeds]
            ax.scatter(np.array(seeds) + (i - 1.5) * 0.16, vals, s=40, marker=mk, color=c, edgecolor=SURFACE, linewidth=0.8, zorder=3, label=name)
        ax.set_xticks(range(1, 6), [f'Seed {s}' for s in range(1, 6)], fontsize=8)
        ax.set_xlim(0.5, 5.5); ax.set_ylabel(label)
        grid_y(ax)
    axes[0].legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=4, fontsize=7.5)
    if not PLAIN:
        fig.suptitle('Errors for each method and seed', x=0.02, ha='left', y=1.1, fontsize=10)
    save(fig, 'fig5_head_to_head_5seeds')


def fig_confusion5():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={'wspace': 0.08})
    labels = ['BLB', 'Brown\nspot', 'Healthy', 'Leaf\nblast', 'Leaf\nscald', 'Narrow\nbrown spot']
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('seq', SEQ)
    for ax, (m, c) in zip(axes, [('Flat', 'flat'), ('CAHSR', 'cahsr')]):
        cm = sum(pd.crosstab(pd.Categorical(DEV5[s].label, CLASSES), pd.Categorical(DEV5[s][c], CLASSES), dropna=False).values for s in range(1, 6))
        rate = cm / cm.sum(1, keepdims=True)
        ax.imshow(rate, cmap=cmap, vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                if cm[i, j]:
                    ax.text(j, i, f'{cm[i, j]}', ha='center', va='center', fontsize=7, color=SURFACE if rate[i, j] > 0.55 else INK)
        ax.set_xticks(range(6), labels, fontsize=7)
        ax.set_yticks(range(6), labels if m == 'Flat' else [''] * 6, fontsize=7)
        ax.set_xlabel('Predicted')
        if m == 'Flat': ax.set_ylabel('True')
        ax.set_title(f'{m}: {int(cm.sum() - np.trace(cm))} errors over 5 seeds', loc='left', fontsize=9)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0)
    if not PLAIN:
        fig.suptitle('Both methods confuse the same three diseases', x=0.02, ha='left', y=1.02, fontsize=10)
    save(fig, 'fig6_confusion_5seeds')


for f in (fig_dataset, fig_variation, fig_head_to_head, fig_confusion, fig_risk_coverage, fig_new_source):
    f()
for f in (fig_variation5, fig_head_to_head5, fig_confusion5):
    f()
