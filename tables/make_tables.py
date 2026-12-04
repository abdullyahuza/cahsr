"""Extra tables for the CAHSR evaluation paper, computed from the result zips in ../results.
    python make_tables.py
Writes one CSV per table and tables.md (all tables, ready to paste) next to this script.
"""
import io, os, json, zipfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
CLASSES = ['bacterial_leaf_blight', 'brown_spot', 'healthy', 'leaf_blast', 'leaf_scald', 'narrow_brown_spot']
NICE = {'bacterial_leaf_blight': 'Bacterial leaf blight', 'brown_spot': 'Brown spot', 'healthy': 'Healthy',
        'leaf_blast': 'Leaf blast', 'leaf_scald': 'Leaf scald', 'narrow_brown_spot': 'Narrow brown spot'}
ARMS = [('Flat', 'flat'), ('Hierarchical base', 'base'), ('CAHSR', 'cahsr')]


def zread(name, member, as_json=False):
    with zipfile.ZipFile(os.path.join(RES, name)) as z:
        b = z.read(member)
    return json.loads(b) if as_json else pd.read_csv(io.BytesIO(b))


H = {s: (zread(f'h2h_seed{s}_results_for_review.zip', 'h2h_predictions_dev.csv'), zread(f'h2h_seed{s}_results_for_review.zip', 'h2h_predictions_hold.csv'),
         zread(f'h2h_seed{s}_results_for_review.zip', 'h2h_checks.json', True), zread(f'h2h_seed{s}_results_for_review.zip', 'h2h_results.csv')) for s in (1, 2)}
assert all(len(H[s][0]) == 3730 and len(H[s][1]) == 810 for s in (1, 2))
assert [int((H[s][0].flat != H[s][0].label).sum()) for s in (1, 2)] == [153, 131]


def pooled(split, col):
    """True and predicted labels pooled over both seeds (and the 3 fold models on the hold-out)."""
    ys, ps = [], []
    for s in (1, 2):
        d = H[s][0] if split == 'dev' else H[s][1]
        cols = [col] if split == 'dev' else [f'{col}_m{k}' for k in range(3)]
        for c in cols:
            ys.append(d.label.values); ps.append(d[c].values)
    return np.concatenate(ys), np.concatenate(ps)


def prf(y, p, c):
    tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


tables = []

# Table 7. Per-class precision, recall and F1, development images, both seeds pooled
rows = []
for split, nm in (('dev', 'Development'), ('hold', 'Hold-out')):
    for c in CLASSES + ['macro']:
        r = {'Images': nm, 'Class': 'Macro average' if c == 'macro' else NICE[c]}
        for arm, col in ARMS:
            y, p = pooled(split, col)
            vals = np.array([prf(y, p, k) for k in CLASSES]).mean(0) if c == 'macro' else prf(y, p, c)
            r.update({f'{arm} P': 100 * vals[0], f'{arm} R': 100 * vals[1], f'{arm} F1': 100 * vals[2]})
        rows.append(r)
T7 = pd.DataFrame(rows)
tables.append(('Table 7. Precision (P), recall (R) and F1 by class, in %. Development pools 2 seeds (7,460 predictions); hold-out pools 2 seeds x 3 fold models (4,860).', 'table7_per_class', T7))

# Table 8. Accuracy by image source, development images, both seeds pooled
rows = []
for src in ['named', 'r6k', 'DSC', 'rls']:
    m = (H[1][0].source == src).values
    r = {'Source': src, 'Images': int(m.sum())}
    for arm, col in ARMS:
        r[f'{arm} accuracy %'] = 100 * np.mean([(H[s][0][col].values[m] == H[s][0].label.values[m]).mean() for s in (1, 2)])
    rows.append(r)
T8 = pd.DataFrame(rows)
tables.append(('Table 9. Development accuracy by image source, mean of 2 seeds. Sources with few images (DSC, rls) are unreliable.', 'table9_by_source', T8))

# Table 9. Changes made by refinement: how many answers it fixed and broke
rows = []
for s in (1, 2):
    d, h = H[s][0], H[s][1]
    y = d.label.values
    for ref_name, ref in (('Flat', 'flat'), ('Hierarchical base', 'base')):
        fixed = int(((d[ref].values != y) & (d.cahsr.values == y)).sum()); broken = int(((d[ref].values == y) & (d.cahsr.values != y)).sum())
        rows.append({'Seed': s, 'CAHSR compared with': ref_name, 'Fixed': fixed, 'Broken': broken, 'Net': fixed - broken})
T9 = pd.DataFrame(rows)
tables.append(('Table 8. Development answers CAHSR fixed and broke, per seed.', 'table8_fixed_broken', T9))

# Table 10. Cost
import timm
params = {n: sum(p.numel() for p in timm.create_model(n, pretrained=False, num_classes=6, **kw).parameters()) / 1e6
          for n, kw in (('resnext50_32x4d', {}), ('vit_small_patch14_dinov2.lvd142m', {'img_size': 224}))}
spec_params = sum(p.numel() for p in timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=False, num_classes=0, img_size=224).parameters()) / 1e6
tm = {s: H[s][2]['train_minutes'] for s in (1, 2)}
mins = lambda key: np.mean([sum(v for k, v in tm[s].items() if k.startswith(key)) for s in (1, 2)])
routed = {s: float(H[s][3][(H[s][3].arm == 'CAHSR') & (H[s][3].data == 'development')].routed_share.iloc[0]) for s in (1, 2)}
routed_h = {s: float(H[s][3][(H[s][3].arm == 'CAHSR') & H[s][3].data.str.startswith('hold-out, mean')].routed_share.iloc[0]) for s in (1, 2)}
T10 = pd.DataFrame([
    {'Method': 'Flat', 'Networks': 'ResNeXt-50', 'Parameters (millions)': params['resnext50_32x4d'], 'Training minutes, 3 folds': mins('flat'),
     'Images sent to a second network, development %': 0.0, 'Same, hold-out %': 0.0},
    {'Method': 'CAHSR', 'Networks': 'ResNeXt-50 + DINOv2 ViT-S/14 per cluster', 'Parameters (millions)': params['resnext50_32x4d'] + spec_params,
     'Training minutes, 3 folds': mins('base') + mins('specialist'),
     'Images sent to a second network, development %': 100 * np.mean(list(routed.values())), 'Same, hold-out %': 100 * np.mean(list(routed_h.values()))},
])
tables.append(('Table 10. Cost per method, mean of 2 seeds on a Tesla T4. Training time excludes data loading; inference time was not measured. '
               f'Images sent to the specialist: seed 1 {100 * routed[1]:.1f}%, seed 2 {100 * routed[2]:.1f}% of development images.', 'table10_cost', T10))

# Table 11. Objectives and what the evidence shows
T11 = pd.DataFrame([
    {'Objective': '1. Baseline single-stage model', 'Where': 'Tables 3 and 7', 'Result': 'Flat ResNeXt-50: 96.2% development accuracy (mean of 2 seeds), 95.1% hold-out'},
    {'Objective': '2. Hierarchical algorithm', 'Where': 'Tables 2, 3 and 4', 'Result': 'No reliable gain; 17.5 more development errors per seed than flat (p = 0.03, unadjusted)'},
    {'Objective': '3. Confidence-based handling of uncertain predictions', 'Where': 'Section 4.4, Table 5, Figure 6', 'Result': 'Referral met 2 of 7 pass marks: 98.15% hold-out coverage, failed on new data'},
    {'Objective': '4. Comparison with the baseline', 'Where': 'Table 4, Figure 4', 'Result': 'CAHSR passed 1 of 5 fixed checks and did not beat the baseline'},
    {'Objective': '5. Cost of specialist refinement', 'Where': 'Table 10', 'Result': 'About twice the parameters; specialist used on 3% to 13% of images'},
])
tables.append(('Table 11. Study objectives and results.', 'table11_objectives', T11))

# write
md = []
for title, fn, t in sorted(tables, key=lambda x: int(x[1].split('_')[0][5:])):
    t.to_csv(os.path.join(HERE, f'{fn}.csv'), index=False, float_format='%.2f')
    fmt = t.copy()
    for c in fmt.columns:
        if fmt[c].dtype.kind == 'f':
            fmt[c] = fmt[c].map(lambda v: f'{v:.1f}')
    md += [f'**{title}**', '', '| ' + ' | '.join(fmt.columns) + ' |', '| ' + ' | '.join('---' for _ in fmt.columns) + ' |']
    md += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in fmt.itertuples(index=False)] + ['']
open(os.path.join(HERE, 'tables.md'), 'w').write('\n'.join(md))
print('\n'.join(md))
