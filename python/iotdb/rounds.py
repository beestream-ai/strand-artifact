"""Summarises repeated benchmark rounds (scripts/bench/rounds.sh) into the medians the paper uses and their spread.

    python rounds.py ROUNDS_DIR [--skip r1,...]

--skip leaves out rounds, e.g. a first round on a freshly started DataNode, whose Java code is still warming up.

ROUNDS_DIR holds r1, r2, ... (one run-all.sh run each). Writes ROUNDS_DIR/agg/:

* latency_summary.csv, forecast_summary.csv, baselines_summary.csv, batch_summary.csv: per query, the median
  across rounds of each round's warm median and stage times (analyze_bench.py's columns), plus warm_min_s and
  warm_max_s;
* batch_engines.csv: per reference engine, mode and batch size, the median across rounds of the warm time
  (median of runs 1..) and of the first call (run 0, which compiles for a new input shape);
* series.csv, concurrency.csv: the medians across rounds, in the raw files' formats (series: one row per name);
* ingest_summary.csv: per run, the median across rounds of its points/s;
* resources_all.csv: the resource samples of all rounds;
* spread.csv: the paper's key ratios per round, with their median, minimum and maximum.
"""
import glob
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def summary(csv, compare):
    """analyze_bench.py's latency_summary for one raw run file."""
    with tempfile.TemporaryDirectory() as d:
        pd.read_csv(csv).to_csv(os.path.join(d, 'latency.csv'), index=False)
        if os.path.exists(compare):
            pd.read_csv(compare).to_csv(os.path.join(d, 'latency_compare.csv'), index=False)
        subprocess.run([sys.executable, os.path.join(HERE, 'analyze_bench.py'), d], check=True, stdout=subprocess.DEVNULL)
        return pd.read_csv(os.path.join(d, 'latency_summary.csv')).set_index('query')


def combine(frames):
    """Median across rounds of every numeric column, with the range of the warm time."""
    allr = pd.concat(frames, keys=range(len(frames)), names=['round', 'query'])
    num = allr.select_dtypes('number')
    med = num.groupby(level='query').median()
    med['warm_min_s'] = num['warm_s'].groupby(level='query').min()
    med['warm_max_s'] = num['warm_s'].groupby(level='query').max()
    med['rounds'] = num['warm_s'].groupby(level='query').count()
    return med


def main(root, skip=()):
    rounds = sorted(d for d in glob.glob(os.path.join(root, 'r*')) if os.path.isdir(d) and os.path.basename(d) not in skip)
    out = os.path.join(root, 'agg')
    os.makedirs(out, exist_ok=True)
    per = {}
    for kind, raw, cmp in [('latency', 'latency.csv', 'latency_compare.csv'), ('forecast', 'forecast.csv', 'forecast_compare.csv'),
                           ('baselines', 'baselines.csv', 'baselines_compare.csv'), ('batch', 'batch.csv', 'batch_compare.csv')]:
        frames = [summary(os.path.join(r, raw), os.path.join(r, cmp)) for r in rounds if os.path.exists(os.path.join(r, raw))]
        if frames:
            per[kind] = frames
            combine(frames).reset_index().to_csv(os.path.join(out, f'{kind}_summary.csv'), index=False)

    be = [pd.read_csv(os.path.join(r, 'batch_engines.csv')) for r in rounds if os.path.exists(os.path.join(r, 'batch_engines.csv'))]
    if be:
        per_round = []
        for b in be:
            g = b.groupby(['model', 'mode', 'batch'])
            per_round.append(pd.DataFrame({'warm_s': g.apply(lambda d: d[d.run > 0].seconds.median()),
                                           'first_s': g.apply(lambda d: d[d.run == 0].seconds.min())}))
        allb = pd.concat(per_round, keys=range(len(per_round)), names=['round'])
        bm = allb.groupby(level=['model', 'mode', 'batch']).median()
        bm['warm_min_s'] = allb.warm_s.groupby(level=['model', 'mode', 'batch']).min()
        bm['warm_max_s'] = allb.warm_s.groupby(level=['model', 'mode', 'batch']).max()
        bm.reset_index().to_csv(os.path.join(out, 'batch_engines.csv'), index=False)
        per['batch_engines'] = per_round

    se = [pd.read_csv(os.path.join(r, 'series.csv')) for r in rounds if os.path.exists(os.path.join(r, 'series.csv'))]
    sm = [s[s.rep > 0].groupby('name').seconds.median() for s in se]
    if sm:
        per['series'] = sm
        m = pd.concat(sm, axis=1).median(axis=1)
        pd.DataFrame({'name': m.index, 'group': '', 'rep': 1, 'seconds': m.values, 'rows': 0, 'udf_stages': '', 'ainode_stages': ''}) \
            .to_csv(os.path.join(out, 'series.csv'), index=False)

    cc = [pd.read_csv(os.path.join(r, 'concurrency.csv')) for r in rounds if os.path.exists(os.path.join(r, 'concurrency.csv'))]
    if cc:
        per['concurrency'] = cc
        allc = pd.concat(cc)
        g = allc.groupby(['query', 'threads'])
        agg = g[['queries', 'errors', 'queries_per_s', 'p50_s', 'p95_s', 'wall_s']].median()
        agg['max_s'] = g['max_s'].max()
        agg['qps_min'] = g['queries_per_s'].min()
        agg['qps_max'] = g['queries_per_s'].max()
        agg.reset_index().to_csv(os.path.join(out, 'concurrency.csv'), index=False)

    ing = {}
    for r in rounds:
        for f in glob.glob(os.path.join(r, 'ingest_*.csv')):
            name = os.path.basename(f)[7:-4]
            if name != 'load':
                ing.setdefault(name, []).append(pd.read_csv(f).points_per_s.iloc[2:].median())
    if ing:
        per['ingest'] = ing
        pd.DataFrame([{'name': k, 'points_per_s': np.median(v), 'min': min(v), 'max': max(v), 'rounds': len(v)} for k, v in ing.items()]) \
            .to_csv(os.path.join(out, 'ingest_summary.csv'), index=False)

    res = [pd.read_csv(f) for r in rounds for f in glob.glob(os.path.join(r, 'resources_*.csv'))]
    if res:
        pd.concat(res).to_csv(os.path.join(out, 'resources_all.csv'), index=False)

    # the paper's key ratios, per round
    rows = []

    def ratio(name, values):
        v = [x for x in values if np.isfinite(x)]
        if v:
            rows.append({'ratio': name, 'median': np.median(v), 'min': min(v), 'max': max(v), 'rounds': len(v),
                         'values': ' '.join(f'{x:.3f}' for x in v)})

    W = lambda s, q: s.loc[q, 'warm_s'] if q in s.index else np.nan
    for det in ['sub_pca', 'matrixprofile', 'sub_knn']:
        for n in ['1000', '10000', '100000', '1000000']:
            ratio(f'ainode/table {det} {n}', [W(s, f'ainode:{det}:{n}') / W(s, f'table:{det}:{n}') for s in per.get('latency', [])])
    for c in ['512', '2048', '8192']:
        ratio(f'builtin/jitcast chronos2 {c}', [W(s, f'ainode-builtin:chronos2:{c}') / W(s, f'jitcast:chronos2:{c}') for s in per.get('latency', [])])
        ratio(f'official/jitcast chronos2 {c}', [W(s, f'ainode-official:chronos2:{c}') / W(s, f'jitcast:chronos2:{c}') for s in per.get('latency', [])])
        for mdl in ['chronos2', 'timestral5m', 'tirex2']:
            ratio(f'reference/jitcast {mdl} {c}', [W(s, f'ainode:{mdl}:{c}') / W(s, f'jitcast:{mdl}:{c}') for s in per.get('forecast', [])])
            ratio(f'compiled/jitcast {mdl} {c}', [W(s, f'ainode-compiled:{mdl}:{c}') / W(s, f'jitcast:{mdl}:{c}') for s in per.get('baselines', [])])
    for det in ['sub_pca', 'matrixprofile']:
        for n in ['1000', '10000', '100000', '1000000']:
            ratio(f'best ainode/table {det} {n}', [min(W(s, f'ainode:{det}:{n}'), W(s, f'ainode-tornado:{det}:{n}')) / W(s, f'table:{det}:{n}')
                                                  for s in per.get('baselines', [])])
    for n in ['1000', '10000', '100000', '1000000']:
        ratio(f'stumpy/table matrixprofile {n}', [W(s, f'ainode-stumpy:matrixprofile:{n}') / W(s, f'table:matrixprofile:{n}')
                                                  for s in per.get('baselines', [])])
    C = lambda s, q: s.loc[q, 'compute_ms'] if q in s.index else np.nan
    for mdl in ['chronos2', 'timestral5m', 'tirex2']:
        for b in [1, 8, 64, 256]:
            for mode in ['eager', 'compiled']:
                ratio(f'batch {mode}/jitcast {mdl} b{b}', [e.loc[(mdl, mode, b), 'warm_s'] * 1e3 / C(s, f'jitcast:{mdl}:b{b}')
                                                           for e, s in zip(per.get('batch_engines', []), per.get('batch', []))
                                                           if (mdl, mode, b) in e.index])
    for k in [1, 8, 64]:
        ratio(f'series builtin/jitcast x{k}', [s.get(f'ainode-builtin:chronos2:x{k}', np.nan) / s.get(f'jitcast:chronos2:x{k}', np.nan) for s in per.get('series', [])])
    for t in [1, 4, 16]:
        def q(c, name):
            r = c[(c['query'] == name) & (c.threads == t)]
            return r.queries_per_s.iloc[0] if len(r) else np.nan
        ratio(f'concurrency table/ainode sub_pca 10k qps t{t}', [q(c, 'anomaly_gpu_table_10k') / q(c, 'ainode_tsbad_10k') for c in per.get('concurrency', [])])
        ratio(f'concurrency jitcast/builtin qps t{t}', [q(c, 'jitcast_forecast_2048') / q(c, 'ainode_forecast_2048') for c in per.get('concurrency', [])])
        ratio(f'concurrency table/ainode-tornado sub_pca 10k qps t{t}', [q(c, 'anomaly_gpu_table_10k') / q(c, 'ainode_tsbad_tornado_10k') for c in per.get('concurrency', [])])
    if 'ingest' in per:
        idle = [(a + b) / 2 for a, b in zip(ing['idle_first'], ing['idle_last'])]
        for k in ['anomaly_gpu_table', 'jitcast_forecast', 'ainode_forecast', 'ainode_tsbad']:
            ratio(f'ingest drop {k} %', [100 * (1 - v / i) for v, i in zip(ing[k], idle)])
    pd.DataFrame(rows).to_csv(os.path.join(out, 'spread.csv'), index=False)
    print(f'{len(rounds)} rounds -> {out}')


if __name__ == '__main__':
    skip = sys.argv[sys.argv.index('--skip') + 1].split(',') if '--skip' in sys.argv else []
    main(sys.argv[1], skip)
