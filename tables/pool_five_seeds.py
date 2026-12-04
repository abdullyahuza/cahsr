"""Pools the five head-to-head seeds (1-2 from h2h zips, 3-5 from rev zips) and applies the fixed decision rule.
    python pool_five_seeds.py
Writes five_seed_*.csv and five_seed_summary.json next to this script."""
import io, os, json, zipfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')


def zread(name, member, as_json=False):
    with zipfile.ZipFile(os.path.join(RES, name)) as z:
        b = z.read(member)
    return json.loads(b) if as_json else pd.read_csv(io.BytesIO(b))


SEEDS = [1, 2, 3, 4, 5]
D, H, CHK, RESL = {}, {}, {}, {}
for s in SEEDS:
    pre, zp = ('h2h', f'h2h_seed{s}_results_for_review.zip') if s <= 2 else ('rev', f'rev_seed{s}_results_for_review.zip')
    D[s] = zread(zp, f'{pre}_predictions_dev.csv'); H[s] = zread(zp, f'{pre}_predictions_hold.csv')
    CHK[s] = zread(zp, f'{pre}_checks.json', True); RESL[s] = zread(zp, f'{pre}_results.csv')
    assert len(D[s]) == 3730 and len(H[s]) == 810 and (D[s].file == D[1].file).all() and (H[s].file == H[1].file).all()
    assert not CHK[s].get('smoke'), s
assert [int((D[s].flat != D[s].label).sum()) for s in (1, 2)] == [153, 131]
y, yh = D[1].label.values, H[1].label.values
groups, groups_h = D[1].group.values, H[1].group.values
FOLD = D[1].fold.values
HL = 'healthy'
rng = np.random.default_rng(0)


def signflip(net, n=100000):
    nz = net[np.abs(net) > 1e-9]
    if not len(nz): return 1.0
    sim = (np.random.default_rng(0).choice([-1, 1], (n, len(nz))) * nz).sum(1)
    return float((1 + (np.abs(sim) >= abs(nz.sum()) - 1e-9).sum()) / (n + 1))


def dev_err(s, a): return int((D[s][a].values != y).sum())
def hold_err(s, a): return float(np.mean([(H[s][f'{a}_m{k}'].values != yh).sum() for k in range(3)]))
def dis_h(s, a): return int(((y != HL) & (D[s][a].values == HL)).sum())
def macro_f1(yt, yp):
    cl = sorted(set(yt))
    f = []
    for c in cl:
        tp = ((yp == c) & (yt == c)).sum(); fp = ((yp == c) & (yt != c)).sum(); fn = ((yp != c) & (yt == c)).sum()
        p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
        f.append(2 * p * r / (p + r) if p + r else 0)
    return float(np.mean(f))


def compare(a, b, seeds):
    """Mean correctness over seeds per image (hold-out: also over 3 fold models), net gain per source photo."""
    na = np.mean([D[s][a].values == y for s in seeds], 0); nb = np.mean([D[s][b].values == y for s in seeds], 0)
    net = pd.Series(nb - na).groupby(groups).sum().values
    boot = np.random.default_rng(0).choice(net, (5000, len(net))).sum(1)
    ha = np.mean([[H[s][f'{a}_m{k}'].values == yh for k in range(3)] for s in seeds], (0, 1))
    hb = np.mean([[H[s][f'{b}_m{k}'].values == yh for k in range(3)] for s in seeds], (0, 1))
    hnet = pd.Series(hb - ha).groupby(groups_h).sum().values
    hboot = np.random.default_rng(0).choice(hnet, (5000, len(hnet))).sum(1)
    return dict(reference=a, method=b, seeds=len(seeds), dev_net_correct_per_seed=float(net.sum()), dev_ci_low=float(np.percentile(boot, 2.5)), dev_ci_high=float(np.percentile(boot, 97.5)),
                dev_p=signflip(net), hold_net_correct_per_model=float(hnet.sum()), hold_ci_low=float(np.percentile(hboot, 2.5)), hold_ci_high=float(np.percentile(hboot, 97.5)), hold_p=signflip(hnet))


# per-seed table
rows = []
for s in SEEDS:
    arms = ['flat', 'base', 'cahsr'] + (['blend', 'dino6'] if s >= 3 else [])
    for a in arms:
        rows.append(dict(seed=s, arm=a, dev_errors=dev_err(s, a), dev_accuracy=100 * (1 - dev_err(s, a) / len(y)), dev_macro_f1=100 * macro_f1(y, D[s][a].values),
                         hold_errors_mean=hold_err(s, a), hold_accuracy=100 * (1 - hold_err(s, a) / len(yh)),
                         hold_macro_f1=100 * np.mean([macro_f1(yh, H[s][f'{a}_m{k}'].values) for k in range(3)]),
                         diseased_called_healthy=dis_h(s, a), folds=[int((D[s][a].values[FOLD == k] != y[FOLD == k]).sum()) for k in range(3)]))
PER = pd.DataFrame(rows)
PER.drop(columns='folds').to_csv(os.path.join(HERE, 'five_seed_per_seed.csv'), index=False, float_format='%.3f')

# mean +- SD
SUM = []
for a, seeds in (('flat', SEEDS), ('base', SEEDS), ('cahsr', SEEDS), ('flat', [3, 4, 5]), ('cahsr', [3, 4, 5]), ('blend', [3, 4, 5]), ('dino6', [3, 4, 5])):
    t = PER[(PER.arm == a) & PER.seed.isin(seeds)]
    r = {'arm': a, 'seeds': ','.join(map(str, seeds))}
    for c in ('dev_errors', 'dev_accuracy', 'dev_macro_f1', 'hold_errors_mean', 'hold_accuracy', 'hold_macro_f1', 'diseased_called_healthy'):
        r[f'{c}_mean'] = t[c].mean(); r[f'{c}_sd'] = t[c].std(ddof=1)
    SUM.append(r)
SUM = pd.DataFrame(SUM)
SUM.to_csv(os.path.join(HERE, 'five_seed_mean_sd.csv'), index=False, float_format='%.3f')

CMP = pd.DataFrame([compare('flat', 'cahsr', SEEDS), compare('base', 'cahsr', SEEDS), compare('flat', 'base', SEEDS),
                    compare('flat', 'blend', [3, 4, 5]), compare('cahsr', 'blend', [3, 4, 5]), compare('flat', 'dino6', [3, 4, 5])])
CMP.to_csv(os.path.join(HERE, 'five_seed_comparisons.csv'), index=False, float_format='%.4f')

# fixed rule, five seeds
f, c = PER[PER.arm == 'flat'].set_index('seed'), PER[PER.arm == 'cahsr'].set_index('seed')
fold_f = np.mean(list(f.folds), 0); fold_c = np.mean(list(c.folds), 0)
fc = CMP.iloc[0]
checks = {'1 fewer development errors pooled, p < 0.05': bool(fc.dev_net_correct_per_seed > 0 and fc.dev_p < 0.05),
          '2 fewer development errors in every seed': bool(all(c.dev_errors[s] < f.dev_errors[s] for s in SEEDS)),
          '3 no fold worse, averaged over seeds': bool((fold_c <= fold_f).all()),
          '4 fewer mean hold-out errors': bool(c.hold_errors_mean.mean() < f.hold_errors_mean.mean()),
          '5 no more diseased called healthy, all seeds': bool(c.diseased_called_healthy.sum() <= f.diseased_called_healthy.sum())}

# settings, clusters, sensitivity, timing (seeds 3-5)
settings = pd.concat([zread(f'rev_seed{s}_results_for_review.zip', 'rev_selected_settings.csv').assign(seed=s) for s in (3, 4, 5)] +
                     [zread(f'h2h_seed{s}_results_for_review.zip', 'h2h_selected_settings.csv').assign(seed=s) for s in (1, 2)])
clusters = pd.concat([zread(f'rev_seed{s}_results_for_review.zip', 'rev_clusters.csv').assign(seed=s) for s in (3, 4, 5)] +
                     [zread(f'h2h_seed{s}_results_for_review.zip', 'h2h_clusters.csv').assign(seed=s) for s in (1, 2)])
gain = pd.concat([zread(f'rev_seed{s}_results_for_review.zip', 'rev_sens_min_gain.csv').assign(seed=s) for s in (3, 4, 5)])
thr = pd.concat([zread(f'rev_seed{s}_results_for_review.zip', 'rev_sens_threshold_clusters.csv').assign(seed=s) for s in (3, 4, 5)])
fixed = pd.concat([zread(f'rev_seed{s}_results_for_review.zip', 'rev_sens_fixed_settings.csv').assign(seed=s) for s in (3, 4, 5)])
timing = pd.concat([zread(f'rev_seed{s}_results_for_review.zip', 'rev_inference_time.csv').assign(seed=s) for s in (3, 4, 5)])
scramble = pd.concat([zread(f'rev_seed{s}_results_for_review.zip', 'rev_label_scramble.csv').assign(seed=s) for s in (3, 4, 5)])
settings.sort_values(['seed', 'fold']).to_csv(os.path.join(HERE, 'five_seed_settings.csv'), index=False)
clusters.sort_values(['seed', 'fold']).to_csv(os.path.join(HERE, 'five_seed_clusters.csv'), index=False)
gain.groupby('min_gain_images').agg(dev_errors_mean=('development_errors', 'mean'), dev_errors_sd=('development_errors', 'std')).to_csv(os.path.join(HERE, 'five_seed_sens_min_gain.csv'), float_format='%.2f')
fixed.groupby(['tau', 'lam']).development_errors.mean().unstack().to_csv(os.path.join(HERE, 'five_seed_sens_fixed.csv'), float_format='%.1f')
thr_tab = thr.groupby('threshold').agg(folds_same_as_3pct=('same_as_3_percent', 'sum'), folds=('same_as_3_percent', 'size'),
                                       folds_with_no_cluster=('clusters', lambda v: int((v == 'none').sum())))
thr_tab.to_csv(os.path.join(HERE, 'five_seed_sens_threshold.csv'))
tm = timing.groupby('arm').agg(ms_batch64_mean=('ms_per_image_batch64', 'mean'), ms_batch64_sd=('ms_per_image_batch64', 'std'),
                               ms_batch1_mean=('ms_per_image_batch1', 'mean'), ms_batch1_sd=('ms_per_image_batch1', 'std'), share_to_dinov2=('share_sent_to_dinov2_hold_out', 'mean'))
tm.to_csv(os.path.join(HERE, 'five_seed_timing.csv'), float_format='%.3f')
routed = {s: float(RESL[s][(RESL[s].arm == 'CAHSR') & (RESL[s].data.str.startswith('development'))].routed_share.iloc[0]) for s in SEEDS}

summary = dict(checks=checks, passed_all=all(checks.values()), fold_errors_flat=fold_f.tolist(), fold_errors_cahsr=fold_c.tolist(),
               routed_share_dev=routed, scramble_unchanged_all=bool(scramble.unchanged.all()),
               blend_weights={s: CHK[s]['blend_weights'] for s in (3, 4, 5)}, gpu={s: CHK[s].get('gpu') for s in SEEDS})
json.dump(summary, open(os.path.join(HERE, 'five_seed_summary.json'), 'w'), indent=1)

pd.set_option('display.width', 250, 'display.max_columns', 40, 'display.float_format', lambda v: f'{v:.3f}')
print(PER.to_string(index=False)); print(); print(SUM.to_string(index=False)); print(); print(CMP.to_string(index=False)); print()
print(json.dumps(summary, indent=1)); print(); print(thr_tab); print(); print(gain.pivot(index='min_gain_images', columns='seed', values='development_errors')); print(); print(tm)
print(); print(settings.sort_values(['seed', 'fold']).to_string(index=False)); print(); print(clusters.sort_values(['seed', 'fold']).to_string(index=False))
