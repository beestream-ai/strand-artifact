#!/usr/bin/env python3
"""Prints Tables 2 to 7 of the paper and the data of Figures 4 to 7 from the raw measurements in results/.

    python3 tables.py                          the paper's numbers
    python3 tables.py --mine DIR               the paper's numbers, and [in brackets] those of your runs (run.sh's $RESULTS)
    python3 tables.py --quick DIR              only the rows of ./run.sh quick
    python3 tables.py --figures DIR            also draws the figures as PDF files into DIR (needs matplotlib)

Needs Python 3.9 or newer and pandas; runs on any machine, without a GPU or a database. A time is the median over the
rounds of each round's warm median; the first run of a query in a round, and the first round after a start, do not count.
"""
import argparse
import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'python', 'iotdb'))
import rounds as R  # noqa: E402

DET = {'sub_pca': 'Sub_PCA', 'matrixprofile': 'MatrixProfile', 'sub_knn': 'Sub_KNN'}
FM = {'chronos2': 'Chronos-2', 'timestral5m': 'Timestral-5M', 'tirex2': 'TiRex-2'}
SIZES = [1000, 10000, 100000, 1000000]
CTX = [512, 2048, 8192]
CLIENTS = {'anomaly_gpu_table_10k': 'Strand, Sub_PCA', 'ainode_tsbad_tornado_10k': 'AINode, Sub_PCA, same algorithm',
           'ainode_tsbad_10k': 'AINode, Sub_PCA, TSB-AD', 'jitcast_forecast_2048': 'Strand, Chronos-2',
           'ainode_forecast_2048': 'AINode, Chronos-2, built-in'}
NA = float('nan')


def ms(x):
    return '--' if x != x else f'{x:,.0f}' if x >= 100 else f'{x:.0f}' if x >= 10 else f'{x:.1f}' if x >= 1 else f'{x:.2f}'


def ratio(x):
    return '--' if x != x else f'{x:,.0f}x' if x >= 10 else f'{x:.1f}x'


def count(x):
    return '--' if x != x else f'{x:,.0f}' if x >= 10 else f'{x:.1f}'


def percent(x):
    return '--' if x != x else f'{x * 100:.0f}%'


class Results:
    """One set of measurements: a user's, or the paper's (results/, whose Chronos-2 rows come from chronos2/). The
    MatrixProfile rows from 100,000 points up come from matrixprofile/, where every query starts on a cooled GPU."""

    def __init__(self, root, paper=False):
        self.root, self.paper, self.cache = root, paper, {}
        self.lat = self.summary('rounds', 'latency.csv')
        self.base = self.summary('rounds', 'baselines.csv')

    def dirs(self, name):
        d = sorted(x for x in glob.glob(os.path.join(self.root, name, 'r[0-9]*')) if os.path.isdir(x))
        return [x for x in d if os.path.basename(x) != 'r1'] or d

    def summary(self, name, raw):
        """Per query, the medians over the rounds of the warm time and of each stage."""
        def read(n):
            fs = [os.path.join(d, raw) for d in self.dirs(n)]
            fs = [R.summary(f, '') for f in fs if os.path.exists(f)]
            return R.combine(fs) if fs else pd.DataFrame(columns=['warm_s', 'compute_ms'])
        s = read(name)
        if self.paper and name in ('rounds', 'far') and raw != 'baselines.csv':
            p = read('chronos2/' + name)
            if len(p):
                p = p[p.index.str.contains('chronos2')]
                s = pd.concat([s[~s.index.isin(p.index)], p])
        if name in ('rounds', 'far') and raw in ('latency.csv', 'baselines.csv'):
            fs = [R.summary(f, '') for f in glob.glob(os.path.join(self.root, 'matrixprofile', name, 'r[2-5]', '*.csv')) if os.path.basename(f) in ('latency.csv', 'baselines.csv')]
            if fs:
                p, long = R.combine(fs), ':matrixprofile:10{5,6}$'
                s = pd.concat([s[~s.index.astype(str).str.contains(long)], p[p.index.str.contains(long)]])
        return s

    def warm(self, name, raw='latency.csv'):
        """Per query, the median over the rounds of the warm time, in ms."""
        if (name, raw) not in self.cache:
            fs = [os.path.join(d, raw) for d in self.dirs(name)]
            fs = [pd.read_csv(f) for f in fs if os.path.exists(f)]
            self.cache[name, raw] = pd.concat([x[x.rep > 0].groupby('name').seconds.median() for x in fs], axis=1).median(axis=1) * 1e3 if fs else pd.Series(dtype=float)
        return self.cache[name, raw]

    def w(self, q):
        return self.lat.warm_s.get(q, NA) * 1e3

    def c(self, q):
        return self.lat.compute_ms.get(q, NA)

    def b(self, q):
        """A time of Tables 5 and 6."""
        path, kind, n = q.split(':')
        if n == '8192' and kind in FM:   # all 8,192 points on both paths, through CALL INFERENCE on AINode
            return self.warm('full_context').get({'jitcast': 'jitcast', 'ainode-eager': 'ci-official', 'ainode-compiled': 'ci-compiled'}[path] + f':{kind}:{n}', NA)
        if path == 'ainode-scamp':
            q = f'ainode-scamp-double:{kind}:{n}'
            return self.w(q) if q in self.lat.index else self.warm('pyscamp').get(q, self.warm('matrixprofile/rounds').get(q, NA))
        if kind == 'matrixprofile' and int(n) >= 100000 and q in self.lat.index:
            return self.w(q)
        return self.base.warm_s.get(q, NA) * 1e3

    def concurrency(self):
        if self.paper:   # three rounds on a DataNode that ran only these queries; AINode's built-in Chronos-2 from chronos2/
            fs = sorted(glob.glob(os.path.join(self.root, 'cores/call/default/r*/concurrency.csv')))
            x = pd.concat([pd.read_csv(f) for f in fs])
            y = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(self.root, 'chronos2/cores/call/default/r*/concurrency.csv')))])
            x = pd.concat([x[x['query'] != 'ainode_forecast_2048'], y[y['query'] == 'ainode_forecast_2048']])
        else:
            fs = [os.path.join(d, 'concurrency.csv') for d in self.dirs('rounds')]
            fs = [pd.read_csv(f) for f in fs if os.path.exists(f)]
            if not fs:
                return pd.Series(dtype=float)
            x = pd.concat(fs)
        return x.groupby(['query', 'threads']).queries_per_s.median()

    def batch(self):
        """Per model, engine and batch size, the time of one call (ms)."""
        out = {q: v for q, v in self.summary('rounds', 'batch.csv').compute_ms.items()}
        fs = [os.path.join(d, 'batch_engines.csv') for d in self.dirs('rounds')]
        fs = [pd.read_csv(f) for f in fs if os.path.exists(f)]
        if fs:
            m = pd.concat([x[x.run > 0].groupby(['model', 'mode', 'batch']).seconds.median() for x in fs], axis=1).median(axis=1) * 1e3
            out.update({f'{mode}:{k}:b{b}': v for (k, mode, b), v in m.items()})
        return out

    def iotbench(self):
        """Table 7: queries/s without and with ingestion, and the ingestion rate as a share of that without analytics."""
        f = os.path.join(self.root, 'iotbench', 'cells.csv')
        if not os.path.exists(f):
            return {}

        def med(f):
            d = pd.read_csv(f)
            d = d[d.ainode_threads.astype(str) == 'default']
            g = d.groupby(['query', 'clients', 'ingest'])[['queries_per_s', 'ingest_mpoints_per_s']].median()
            g['share'] = g.ingest_mpoints_per_s / g.ingest_mpoints_per_s[('none', 0, 1)]
            return g
        g = med(f)
        f = os.path.join(self.root, 'iotbench', 'cells_chronos_fixed.csv')
        if self.paper:
            h = med(f)
            h = h[h.index.get_level_values(0).str.startswith('ainode_forecast')]
            g = pd.concat([g.drop(h.index, errors='ignore'), h])
        return {q: (g.queries_per_s.get((q, 16, 0), NA), g.queries_per_s.get((q, 16, 1), NA), g.share.get((q, 16, 1), NA))
                for q in g.index.get_level_values(0).unique()}


def show(title, head, rows, paper, mine):
    """rows: (labels, formats, function from Results to the values)."""
    out = []
    for labels, fmts, fn in rows:
        p = [f(v) for f, v in zip(fmts, fn(paper))] if paper else None
        u = [f(v) for f, v in zip(fmts, fn(mine))] if mine else None
        out.append(list(labels) + ([f'{a} [{b}]' for a, b in zip(p, u)] if p and u else p or u))
    wid = [max(len(str(r[i])) for r in [head] + out) for i in range(len(head))]
    nl = len(rows[0][0])
    line = lambda r: '  '.join(str(c).ljust(wid[i]) if i < nl else str(c).rjust(wid[i]) for i, c in enumerate(r)).rstrip()
    print(f'\n{title}\n' + '-' * len(line(head)) + '\n' + line(head))
    for r in out:
        print(line(r))


def tables(paper, mine):
    # ---- Table 2
    def spread(name, num, den, raw=None, qps=False):
        def fn(r):
            v = []
            if qps:
                ds = [os.path.join(d, 'concurrency.csv') for d in r.dirs('rounds')]
                for f in filter(os.path.exists, ds):
                    c = pd.read_csv(f).set_index(['query', 'threads']).queries_per_s
                    v.append(c.get((num, 16), NA) / c.get((den, 16), NA))
            else:
                n = 'chronos2/rounds' if r.paper and 'builtin' in num else 'matrixprofile/rounds' if 'matrixprofile' in num and r.dirs('matrixprofile/rounds') else 'rounds'
                for f in filter(os.path.exists, [os.path.join(d, raw) for d in r.dirs(n)]):
                    x = pd.read_csv(f)
                    m = x[x.rep > 0].groupby('name').seconds.median()
                    v.append(m.get(num, NA) / m.get(den, NA))
            s = pd.Series(v, dtype=float)
            return [s.median(), s.min(), s.max()]
        return (name,), (lambda x: '--' if x != x else f'{x:.1f}x',) * 3, fn
    t = [spread('Sub_PCA, 100,000, vs AINode (TSB-AD)', 'ainode:sub_pca:100000', 'table:sub_pca:100000', 'latency.csv'),
         spread('Sub_PCA, 100,000, vs same algorithm', 'ainode-tornado:sub_pca:100000', 'table:sub_pca:100000', 'baselines.csv'),
         spread('MatrixProfile, 100,000, vs AINode (TSB-AD)', 'ainode:matrixprofile:100000', 'table:matrixprofile:100000', 'latency.csv'),
         spread('Chronos-2, 2,048, vs built-in', 'ainode-builtin:chronos2:2048', 'jitcast:chronos2:2048', 'latency.csv')]
    t += [spread(f'{FM[k]}, 2,048, vs compiled', f'ainode-compiled:{k}:2048', f'jitcast:{k}:2048', 'baselines.csv') for k in FM]
    t += [spread('Sub_PCA 10k, 16 clients, vs AINode (TSB-AD)', 'anomaly_gpu_table_10k', 'ainode_tsbad_10k', qps=True),
          spread('Sub_PCA 10k, 16 clients, vs same algorithm', 'anomaly_gpu_table_10k', 'ainode_tsbad_tornado_10k', qps=True)]
    show('Table 2. Strand\'s lead in each round: median and range', ['comparison', 'median', 'min', 'max'], t, paper, mine)

    # ---- Tables 3 and 4
    lat, stg = [], []
    for d in DET:
        for n in SIZES[:3 if d == 'sub_knn' else 4]:
            s, a = f'table:{d}:{n}', f'ainode:{d}:{n}'
            lat.append(((DET[d], f'{n:,}'), (ms, ms, ratio), lambda r, s=s, a=a: (r.w(s), r.w(a), r.w(a) / r.w(s))))
            stg.append(((DET[d], f'{n:,}'), (ms, ms, ms, ms), lambda r, s=s, a=a: (r.c(s), r.c(a), r.w(s) - r.c(s), r.w(a) - r.c(a))))
    for c in CTX:
        for v, name in (('builtin', 'Chronos-2, built-in'), ('official', 'Chronos-2, official')):
            s, a = f'jitcast:chronos2:{c}', f'ainode-{v}:chronos2:{c}'
            lat.append(((name, f'{c:,}'), (ms, ms, ratio), lambda r, s=s, a=a: (r.w(s), r.w(a), r.w(a) / r.w(s))))
            stg.append(((name, f'{c:,}'), (ms, ms, ms, ms), lambda r, s=s, a=a: (r.c(s), r.c(a), r.w(s) - r.c(s), r.w(a) - r.c(a))))
    show('Table 3. One warm query (ms)', ['workload', 'points', 'Strand', 'AINode', 'speed-up'], lat, paper, mine)
    show('Table 4. Its compute stage and everything else (ms); for the built-in Chronos-2, compute is the whole inference step',
         ['workload', 'points', 'compute, Strand', 'AINode', 'other, Strand', 'AINode'], stg, paper, mine)

    # ---- Table 5
    t = []
    for d in ('sub_pca', 'matrixprofile'):
        for n in SIZES:
            def fn(r, d=d, n=n):
                v = [r.b(f'{p}:{d}:{n}') for p in ('table', 'ainode', 'ainode-tornado', 'ainode-scamp')]
                a = [x for x in v[1:] if x == x]
                return v + [min(a) / v[0] if a else NA]
            t.append(((DET[d], f'{n:,}'), (ms, ms, ms, ms, ratio), fn))
    show('Table 5. Anomaly scores against stronger AINode baselines (ms)', ['detector', 'points', 'Strand', 'TSB-AD', 'same algorithm', 'pyscamp', 'vs fastest'], t, paper, mine)

    # ---- Table 6
    t = []
    for k in FM:
        for c in CTX:
            fn = lambda r, k=k, c=c: (lambda j, e, x: (j, e, x, e / j, x / j))(*(r.b(f'{p}:{k}:{c}') for p in ('jitcast', 'ainode-eager', 'ainode-compiled')))
            t.append(((FM[k], f'{c:,}'), (ms, ms, ms, ratio, ratio), fn))
    show('Table 6. Forecasts against the reference engines (ms)', ['model', 'context', 'jitCast', 'eager', 'compiled', 'vs eager', 'vs compiled'], t, paper, mine)

    # ---- Table 7
    t = [((n,), (count, count, percent), lambda r, q=q: r.iotbench().get(q, (NA,) * 3)) for q, n in
         (('strand_subpca', 'Strand, Sub_PCA'), ('ainode_same', 'AINode, Sub_PCA, same algorithm'), ('ainode_gemm', 'AINode, Sub_PCA, TSB-AD'),
          ('strand_forecast', 'Strand, Chronos-2'), ('ainode_forecast', 'AINode, Chronos-2, built-in'))]
    show('Table 7. 16 clients next to IoT-Benchmark\'s mixed workload', ['query', 'queries/s alone', 'while ingesting', 'ingestion kept'], t, paper, mine)


def figure_data(paper, mine):
    batch = {id(r): r.batch() for r in (paper, mine) if r}
    t = []
    for k in FM:
        for b in (1, 8, 64, 256):
            def fn(r, k=k, b=b):
                x = batch[id(r)]
                j = x.get(f'jitcast:{k}:b{b}', NA)
                return j, x.get(f'eager:{k}:b{b}', NA) / j, x.get(f'compiled:{k}:b{b}', NA) / j
            t.append(((FM[k], b), (ms, ratio, ratio), fn))
    show('Figure 4. One engine call over B series of 2,048 points', ['model', 'B', 'jitCast (ms)', 'vs eager', 'vs compiled'], t, paper, mine)

    if paper:
        near, far = paper, paper.summary('far', 'baselines.csv')
        t = []
        for d in ('sub_pca', 'matrixprofile'):
            for n in SIZES[:4 if d == 'sub_pca' else 3]:
                best = lambda s, d=d, n=n: min(s.warm_s[f'ainode:{d}:{n}'], s.warm_s[f'ainode-tornado:{d}:{n}']) / s.warm_s[f'table:{d}:{n}']
                t.append(((DET[d], f'{n:,}'), (ratio, ratio), lambda r, best=best: (best(near.base), best(far))))
        for k in FM:
            v = lambda s, k=k: s.warm_s[f'ainode-compiled:{k}:2048'] / s.warm_s[f'jitcast:{k}:2048']
            t.append(((FM[k], '2,048'), (ratio, ratio), lambda r, v=v: (v(near.base), v(far))))
        show('Figure 5. Strand\'s lead with AINode on the same host and across the network (paper only)', ['workload', 'points', 'same host', 'network'], t, paper, None)

        a, b = paper.warm('chronos2/cluster', 'a100_aieval.csv'), paper.warm('chronos2/cluster', 'a10_clus.csv')
        t = [((n,), (ms, ms, ratio, ms, ms, ratio), lambda r, s=s, x=x: (a[s], a[x], a[x] / a[s], b[s], b[x], b[x] / b[s])) for n, s, x in
             (('Sub_PCA, 100,000', 'table:sub_pca:100000', 'ainode-tornado:sub_pca:100000'), ('Sub_PCA, 1,000,000', 'table:sub_pca:1000000', 'ainode-tornado:sub_pca:1000000'),
              ('Chronos-2, 2,048', 'jitcast:chronos2:2048', 'ainode-builtin:chronos2:2048'), ('Chronos-2, 64 series', 'jitcast:chronos2:x64', 'ainode-builtin:chronos2:x64'))]
        show('Figure 6. Two DataNodes, data on the first (A100, next to AINode) or the second (A10); ms (paper only)',
             ['workload', 'Strand, first', 'AINode', 'speed-up', 'Strand, second', 'AINode', 'speed-up'], t, paper, None)

    c = {id(r): r.concurrency() for r in (paper, mine) if r}
    t = [((n,), (count,) * 3, lambda r, q=q: [c[id(r)].get((q, k), NA) for k in (1, 4, 16)]) for q, n in CLIENTS.items()]
    show('Figure 7. Queries per second with concurrent clients', ['query', '1 client', '4 clients', '16 clients'], t, paper, mine)


def draw(paper, mine, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    col = dict(zip(FM, ('#0072B2', '#E69F00', '#009E73')))
    src = [('paper', paper)] + ([('yours', mine)] if mine else [])
    fig, ax = plt.subplots(1, len(src), figsize=(4.2 * len(src), 3), squeeze=False, sharey=True)
    for a, (name, r) in zip(ax[0], src):
        x = r.batch()
        for k in FM:
            for mode, ls in (('compiled', '-'), ('eager', '--')):
                a.plot([1, 8, 64, 256], [x.get(f'{mode}:{k}:b{b}', NA) / x.get(f'jitcast:{k}:b{b}', NA) for b in (1, 8, 64, 256)], ls, marker='o', ms=4, color=col[k], label=f'{FM[k]}, {mode}')
        a.axhline(1, color='#999999', lw=1)
        a.set(xscale='log', title=name, xlabel='series per call', xticks=[1, 8, 64, 256], xticklabels=[1, 8, 64, 256])
    ax[0][0].set_ylabel("jitCast's speed-up")
    ax[0][0].legend(fontsize=6)
    fig.savefig(os.path.join(out, 'figure4.pdf'), bbox_inches='tight')

    far = paper.summary('far', 'baselines.csv')
    lab, near_v, far_v = [], [], []
    for d, s, ns in (('sub_pca', 'PCA', SIZES), ('matrixprofile', 'MP', SIZES[:3])):
        for n, k in zip(ns, ('1k', '10k', '100k', '1M')):
            f = lambda t: min(t.warm_s[f'ainode:{d}:{n}'], t.warm_s[f'ainode-tornado:{d}:{n}']) / t.warm_s[f'table:{d}:{n}']
            lab.append(f'{s}-{k}'), near_v.append(f(paper.base)), far_v.append(f(far))
    for k in FM:
        f = lambda t: t.warm_s[f'ainode-compiled:{k}:2048'] / t.warm_s[f'jitcast:{k}:2048']
        lab.append(FM[k]), near_v.append(f(paper.base)), far_v.append(f(far))
    a, b = paper.warm('chronos2/cluster', 'a100_aieval.csv'), paper.warm('chronos2/cluster', 'a10_clus.csv')
    q = [('table:sub_pca:100000', 'ainode-tornado:sub_pca:100000'), ('table:sub_pca:1000000', 'ainode-tornado:sub_pca:1000000'),
         ('jitcast:chronos2:2048', 'ainode-builtin:chronos2:2048'), ('jitcast:chronos2:x64', 'ainode-builtin:chronos2:x64')]
    for name, l, v, w, keys in (('figure5', lab, near_v, far_v, ('AINode on the same host', 'AINode across the network')),
                                ('figure6', ['PCA-100k', 'PCA-1M', 'Chronos-2', '64 series'], [a[y] / a[x] for x, y in q], [b[y] / b[x] for x, y in q], ('data on the first DataNode', 'data on the second'))):
        fig, ax = plt.subplots(figsize=(6 if len(l) > 5 else 4, 2.6))
        i = range(len(l))
        ax.bar([x - 0.2 for x in i], v, 0.38, color='#0072B2', label=keys[0])
        ax.bar([x + 0.2 for x in i], w, 0.38, color='#E69F00', label=keys[1])
        ax.axhline(1, color='#999999', lw=1)
        ax.set_xticks(list(i), l, rotation=35, ha='right', fontsize=7)
        ax.set_ylabel("Strand's speed-up")
        ax.legend(fontsize=7)
        fig.savefig(os.path.join(out, name + '.pdf'), bbox_inches='tight')

    fig, ax = plt.subplots(1, len(src), figsize=(4.2 * len(src), 3), squeeze=False, sharey=True)
    for a, (name, r) in zip(ax[0], src):
        c = r.concurrency()
        for (k, n), color, ls in zip(CLIENTS.items(), ('#0072B2', '#E69F00', '#CC79A7', '#0072B2', '#E69F00'), ('-', '-', '-', '--', '--')):
            a.plot([1, 4, 16], [c.get((k, t), NA) for t in (1, 4, 16)], ls, marker='o', ms=4, color=color, label=n)
        a.set(xscale='log', yscale='log', title=name, xlabel='clients', xticks=[1, 4, 16], xticklabels=[1, 4, 16])
    ax[0][0].set_ylabel('queries per second')
    ax[0][0].legend(fontsize=6)
    fig.savefig(os.path.join(out, 'figure7.pdf'), bbox_inches='tight')
    print(f'\nfigures 4 to 7 -> {out}')


def quick(paper, root):
    mine = Results(os.path.dirname(os.path.abspath(root)))
    m = mine.warm(os.path.basename(os.path.abspath(root)))
    rows = [('Sub_PCA', n, 'table:sub_pca', a) for n in (10000, 100000) for a in ('ainode:sub_pca', 'ainode-tornado:sub_pca')] + \
           [('MatrixProfile', n, 'table:matrixprofile', 'ainode:matrixprofile') for n in (10000, 100000)] + \
           [('Chronos-2', 2048, 'jitcast:chronos2', a) for a in ('ainode-builtin:chronos2', 'ainode-compiled:chronos2')]
    names = {'ainode:sub_pca': 'TSB-AD', 'ainode-tornado:sub_pca': 'same algorithm', 'ainode:matrixprofile': 'TSB-AD', 'ainode-builtin:chronos2': 'built-in', 'ainode-compiled:chronos2': 'compiled'}

    def fn(r, s, a, n):
        get = (lambda q: m.get(q, NA)) if r is mine else (lambda q: r.w(q) if q in r.lat.index and 'compiled' not in a and 'tornado' not in a else r.b(q))
        x, y = get(f'{s}:{n}'), get(f'{a}:{n}')
        return x, y, y / x
    show('One warm query (ms): paper [yours]', ['workload', 'points', 'AINode runs', 'Strand', 'AINode', 'speed-up'],
         [((w, f'{n:,}', names[a]), (ms, ms, ratio), lambda r, s=s, a=a, n=n: fn(r, s, a, n)) for w, n, s, a in rows], paper, mine)
    f = os.path.join(root, 'concurrency.csv')
    if os.path.exists(f):
        c = {id(paper): paper.concurrency(), id(mine): pd.read_csv(f).groupby(['query', 'threads']).queries_per_s.median()}
        show('Queries per second, Sub_PCA over 10,000 points: paper [yours]', ['path', '1 client', '16 clients'],
             [((CLIENTS[q],), (count, count), lambda r, q=q: [c[id(r)].get((q, k), NA) for k in (1, 16)]) for q in ('anomaly_gpu_table_10k', 'ainode_tsbad_tornado_10k')], paper, mine)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mine', metavar='DIR'), ap.add_argument('--quick', metavar='DIR'), ap.add_argument('--figures', metavar='DIR')
    a = ap.parse_args()
    paper = Results(os.path.join(HERE, 'results'), paper=True)
    if a.quick:
        return quick(paper, a.quick)
    mine = Results(a.mine) if a.mine else None
    if mine:
        print('Each cell: the paper [your runs]; -- was not measured.')
    tables(paper, mine)
    figure_data(paper, mine)
    if a.figures:
        draw(paper, mine, a.figures)


if __name__ == '__main__':
    main()
