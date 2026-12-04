"""All five-seed tables for the revised chapter, written to revision_tables.json (and printed).
Uses pool_five_seeds.py outputs and the raw prediction files in ../results."""
import io, os, json, zipfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
CLASSES = ['bacterial_leaf_blight', 'brown_spot', 'healthy', 'leaf_blast', 'leaf_scald', 'narrow_brown_spot']
NICE = dict(zip(CLASSES, ['Bacterial leaf blight', 'Brown spot', 'Healthy', 'Leaf blast', 'Leaf scald', 'Narrow brown spot']))


def zread(name, member):
    with zipfile.ZipFile(os.path.join(RES, name)) as z:
        return pd.read_csv(io.BytesIO(z.read(member)))


SEEDS = [1, 2, 3, 4, 5]
D, H = {}, {}
for s in SEEDS:
    pre, zp = ('h2h', f'h2h_seed{s}_results_for_review.zip') if s <= 2 else ('rev', f'rev_seed{s}_results_for_review.zip')
    D[s] = zread(zp, f'{pre}_predictions_dev.csv'); H[s] = zread(zp, f'{pre}_predictions_hold.csv')
y, yh = D[1].label.values, H[1].label.values
out = {}

# per-class precision / recall / F1, pooled over five seeds (dev) and five seeds x 3 fold models (hold-out)
def prf(yt, yp, c):
    tp = ((yp == c) & (yt == c)).sum(); fp = ((yp == c) & (yt != c)).sum(); fn = ((yp != c) & (yt == c)).sum()
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return 100 * p, 100 * r, 100 * (2 * p * r / (p + r) if p + r else 0.0)

per_class = {}
for split in ('dev', 'hold'):
    rows = []
    for c in CLASSES + ['macro']:
        row = ['Macro average' if c == 'macro' else NICE[c]]
        for a in ('flat', 'base', 'cahsr'):
            if split == 'dev':
                yt = np.concatenate([y for s in SEEDS]); yp = np.concatenate([D[s][a].values for s in SEEDS])
            else:
                yt = np.concatenate([yh for s in SEEDS for k in range(3)]); yp = np.concatenate([H[s][f'{a}_m{k}'].values for s in SEEDS for k in range(3)])
            v = np.mean([prf(yt, yp, k) for k in CLASSES], 0) if c == 'macro' else prf(yt, yp, c)
            row += [round(float(x), 1) for x in v]
        rows.append(row)
    per_class[split] = rows
out['per_class'] = per_class

# fixed and broken against flat and against the hierarchical base, per seed
fb = []
for s in SEEDS:
    for ref, nm in (('flat', 'Flat baseline'), ('base', 'Hierarchical base')):
        fixed = int(((D[s][ref].values != y) & (D[s].cahsr.values == y)).sum()); broken = int(((D[s][ref].values == y) & (D[s].cahsr.values != y)).sum())
        fb.append([s, nm, fixed, broken, fixed - broken])
out['fixed_broken'] = fb

# accuracy by source, mean of five seeds
src = []
for so in ['named', 'r6k', 'DSC', 'rls']:
    m = (D[1].source == so).values
    src.append([so, int(m.sum())] + [round(100 * float(np.mean([(D[s][a].values[m] == y[m]).mean() for s in SEEDS])), 1) for a in ('flat', 'base', 'cahsr')])
out['by_source'] = src

# confusion matrices summed over five seeds
out['confusion'] = {a: pd.crosstab(pd.Categorical(np.concatenate([y] * 5), CLASSES), pd.Categorical(np.concatenate([D[s][a].values for s in SEEDS]), CLASSES), dropna=False).values.tolist() for a in ('flat', 'cahsr')}

for name in ('five_seed_per_seed', 'five_seed_mean_sd', 'five_seed_comparisons', 'five_seed_settings', 'five_seed_clusters', 'five_seed_sens_min_gain', 'five_seed_sens_threshold', 'five_seed_timing'):
    out[name] = pd.read_csv(os.path.join(HERE, f'{name}.csv')).to_dict(orient='records')
out['summary'] = json.load(open(os.path.join(HERE, 'five_seed_summary.json')))
json.dump(out, open(os.path.join(HERE, 'revision_tables.json'), 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('per_class', 'fixed_broken', 'by_source', 'five_seed_sens_min_gain', 'five_seed_sens_threshold')}, indent=0)[:6000])
