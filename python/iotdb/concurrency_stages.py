"""AINode's detector stages under concurrent clients: for each round of a rounds directory, the median compute time
of one Sub_PCA request (TSB-AD's detector and the same-algorithm one) and the GPU utilisation, per client count.

    python concurrency_stages.py ROUNDS_DIR [--skip r1]

Reads rN/ainode_timing_concurrency.csv (AINode's stage lines written during the concurrency phase) and
rN/resources_concurrency.csv; the concurrency phase runs each query for 20 s at 1, 4 and 16 clients in turn.
Writes ROUNDS_DIR/agg/ainode_concurrency_stages.csv with the median across rounds.
"""
import glob
import os
import sys

import pandas as pd

SEGMENT_MS = 20500
CLIENTS = [1, 4, 16]


def stages(path):
    rows = []
    for line in open(path):
        p = line.strip().split(',', 3)
        if len(p) < 4 or not p[0].isdigit():
            continue
        kv = dict(x.split('=') for x in p[3].split(';') if '=' in x)
        rows.append({'t': int(p[0]), 'name': p[1], **{k: float(v) for k, v in kv.items()}})
    return pd.DataFrame(rows)


def main(root, skip=()):
    out = []
    for rd in sorted(glob.glob(os.path.join(root, 'r*'))):
        f = os.path.join(rd, 'ainode_timing_concurrency.csv')
        if os.path.basename(rd) in skip or not os.path.exists(f):
            continue
        st, res = stages(f), pd.read_csv(os.path.join(rd, 'resources_concurrency.csv'))
        for name, variant in [('tsbad_gpu:sub_pca', 'tsbad'), ('tsbad_gpu:sub_pca:tornado', 'same_algorithm')]:
            x = st[st.name == name].sort_values('t')
            seg = (x.t - x.t.min()) // SEGMENT_MS
            for s, g in x.groupby(seg):
                r = res[(res.epoch_ms >= g.t.min()) & (res.epoch_ms <= g.t.max())]
                out.append({'round': os.path.basename(rd), 'variant': variant, 'clients': CLIENTS[int(s)],
                            'compute_ms': g.compute.median(), 'gpu_util_pct': r.gpu_util_pct.median()})
        # the table function's Sub_PCA runs in the minute before AINode's: its GPU utilisation for contrast
        first = st[st.name == 'tsbad_gpu:sub_pca'].t.min()
        for s, c in enumerate(CLIENTS):
            lo = first - (3 - s) * SEGMENT_MS
            r = res[(res.epoch_ms >= lo + 1000) & (res.epoch_ms < lo + SEGMENT_MS - 1000)]
            out.append({'round': os.path.basename(rd), 'variant': 'strand_table', 'clients': c,
                        'compute_ms': float('nan'), 'gpu_util_pct': r.gpu_util_pct.median()})
    df = pd.DataFrame(out)
    agg = df.groupby(['variant', 'clients'])[['compute_ms', 'gpu_util_pct']].median().reset_index()
    os.makedirs(os.path.join(root, 'agg'), exist_ok=True)
    agg.to_csv(os.path.join(root, 'agg', 'ainode_concurrency_stages.csv'), index=False)
    print(agg.to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[sys.argv.index('--skip') + 1].split(',') if '--skip' in sys.argv else [])
