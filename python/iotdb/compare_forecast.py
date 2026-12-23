"""Compares jitcast_forecast (in the DataNode) with AINode's forecast and with the official PyTorch Chronos-2.

Two phases, because the IoTDB client and the reference engine live in different Python environments:

    # with the IoTDB Python client (e.g. AINode's venv)
    python compare_forecast.py sql --dataset_dir TSB-AD-U --file_list LIST.csv --out FC.npz \
        [--context 2048] [--horizon 96] [--series 20] [--model chronos-2] [--ainode_model chronos2]
    # with chronos-forecasting and PyTorch
    python compare_forecast.py ref --npz FC.npz --ckpt CKPT_DIR --out FC.csv [--device cuda]

The sql phase takes the first --context points after the first --horizon of each series as the context,
keeps the next --horizon points as the truth, loads the contexts into the table aieval.fc (one device per
series) and runs, for each series,

    SELECT * FROM jitcast_forecast(targets => (SELECT time, s FROM aieval.fc WHERE device = '<id>'),
                                   model_id => '<model>', output_length => H)
    SELECT * FROM forecast(targets => (SELECT time, s FROM aieval.fc WHERE device = '<id>'),
                           model_id => '<ainode_model>', output_length => H)

When the AINode model is itself the reference implementation (timestral_official, tirex2_official), the pair
phase compares the two paths directly, without a third engine:

    python compare_forecast.py pair --npz FC.npz --out FC.csv

The ref phase runs Chronos2Pipeline.predict on the same contexts (float32) and reports, per series, the
largest difference of each engine's median from the reference's, relative to the context's standard deviation,
and each engine's MAE against the truth.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd


def phase_sql(args):
    from iotdb.table_session import TableSession, TableSessionConfig
    from iotdb.utils.IoTDBConstants import TSDataType
    from iotdb.utils.Tablet import ColumnType, Tablet

    files = pd.read_csv(args.file_list)['file_name'].tolist()
    s = TableSession(TableSessionConfig(node_urls=[f'{args.host}:{args.port}'], username='root', password='root'))
    s.execute_non_query_statement('CREATE DATABASE IF NOT EXISTS aieval')
    s.execute_non_query_statement('USE aieval')
    s.execute_non_query_statement('CREATE TABLE IF NOT EXISTS fc (device STRING TAG, s DOUBLE FIELD)')
    H, L = args.horizon, args.context
    ids, ctx, truth, names = [], [], [], []
    for f in files:
        x = pd.read_csv(os.path.join(args.dataset_dir, f)).dropna().iloc[:, 0].astype(float).to_numpy()
        if len(x) < L + 2 * H:
            continue
        c, y = x[H:H + L], x[H + L:H + L + H]
        if np.std(c) == 0:
            continue
        dev = f'c{L}_{len(ids)}'
        s.execute_non_query_statement(f"DELETE FROM fc WHERE device = '{dev}'")
        t0 = 1_700_000_000_000
        rows = [[dev, float(v)] for v in c]
        s.insert(Tablet('fc', ['device', 's'], [TSDataType.STRING, TSDataType.DOUBLE], rows,
                        [t0 + i * 1000 for i in range(L)], [ColumnType.TAG, ColumnType.FIELD]))
        ids.append(dev)
        ctx.append(c)
        truth.append(y)
        names.append(f)
        if len(ids) == args.series:
            break

    def run(sql):
        t = time.perf_counter()
        r = s.execute_query_statement(sql)
        df = r.todf()
        r.close_operation_handle()
        return df.iloc[:, -1].to_numpy(dtype=float), time.perf_counter() - t

    jit, ain, tj, ta = [], [], [], []
    for dev in ids:
        q = f"(SELECT time, s FROM fc WHERE device = '{dev}')"
        # warm-up of both paths on the first series
        reps = 2 if dev == ids[0] else 1
        for _ in range(reps):
            j, dj = run(f"SELECT * FROM jitcast_forecast(targets => {q}, model_id => '{args.model}', output_length => {H})")
            a, da = run(f"SELECT * FROM forecast(targets => {q}, model_id => '{args.ainode_model}', output_length => {H})")
        jit.append(j)
        ain.append(a)
        tj.append(dj)
        ta.append(da)
        print(f'{dev}: jitcast {dj * 1e3:.1f} ms, AINode {da * 1e3:.1f} ms', flush=True)
    s.close()
    np.savez(args.out, names=np.array(names), ids=np.array(ids), context=np.array(ctx), truth=np.array(truth),
             jitcast=np.array(jit), ainode=np.array(ain), t_jitcast=np.array(tj), t_ainode=np.array(ta))


def phase_ref(args):
    import torch
    from chronos import Chronos2Pipeline

    d = np.load(args.npz)
    ctx = d['context'].astype(np.float32)
    pipe = Chronos2Pipeline.from_pretrained(args.ckpt, device_map=args.device)
    H = d['truth'].shape[1]
    t = time.perf_counter()
    out = pipe.predict([c.reshape(1, -1) for c in ctx], prediction_length=H)
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    secs = time.perf_counter() - t
    levels = list(pipe.quantiles)
    qi = levels.index(0.5)
    ref = np.stack([o[0, qi].float().cpu().numpy() for o in out])
    rows = []
    for i, name in enumerate(d['names']):
        sd = float(np.std(ctx[i]))
        rows.append(dict(
            file=name, n=ctx.shape[1],
            jitcast_vs_ref=float(np.max(np.abs(d['jitcast'][i] - ref[i])) / sd),
            ainode_vs_ref=float(np.max(np.abs(d['ainode'][i] - ref[i])) / sd),
            mae_ref=float(np.mean(np.abs(ref[i] - d['truth'][i]))),
            mae_jitcast=float(np.mean(np.abs(d['jitcast'][i] - d['truth'][i]))),
            mae_ainode=float(np.mean(np.abs(d['ainode'][i] - d['truth'][i]))),
            ms_jitcast=1e3 * float(d['t_jitcast'][i]), ms_ainode=1e3 * float(d['t_ainode'][i])))
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    pd.set_option('display.width', 200)
    print(df.to_string(index=False, float_format=lambda v: f'{v:.3g}'))
    print(f'\nreference: {len(ctx)} series in one predict call, {secs:.3f} s')
    print('largest |median - reference| / std(context): jitcast %.2e, AINode %.2e'
          % (df.jitcast_vs_ref.max(), df.ainode_vs_ref.max()))
    print('mean MAE against the truth: reference %.6g, jitcast %.6g, AINode %.6g'
          % (df.mae_ref.mean(), df.mae_jitcast.mean(), df.mae_ainode.mean()))


def phase_pair(args):
    d = np.load(args.npz)
    ctx = d['context'].astype(np.float32)
    rows = []
    for i, name in enumerate(d['names']):
        sd = float(np.std(ctx[i]))
        rows.append(dict(
            file=name, n=ctx.shape[1],
            jitcast_vs_ainode=float(np.max(np.abs(d['jitcast'][i] - d['ainode'][i])) / sd),
            mae_jitcast=float(np.mean(np.abs(d['jitcast'][i] - d['truth'][i]))),
            mae_ainode=float(np.mean(np.abs(d['ainode'][i] - d['truth'][i]))),
            ms_jitcast=1e3 * float(d['t_jitcast'][i]), ms_ainode=1e3 * float(d['t_ainode'][i])))
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print('largest |jitcast - AINode| / std(context): %.2e' % df.jitcast_vs_ainode.max())
    print('mean MAE against the truth: jitcast %.6g, AINode %.6g' % (df.mae_jitcast.mean(), df.mae_ainode.mean()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='phase', required=True)
    a = sub.add_parser('sql')
    a.add_argument('--dataset_dir', required=True)
    a.add_argument('--file_list', required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--context', type=int, default=2048)
    a.add_argument('--horizon', type=int, default=96)
    a.add_argument('--series', type=int, default=20)
    a.add_argument('--model', default='chronos-2')
    a.add_argument('--ainode_model', default='chronos2')
    a.add_argument('--host', default='127.0.0.1')
    a.add_argument('--port', type=int, default=6667)
    b = sub.add_parser('ref')
    b.add_argument('--npz', required=True)
    b.add_argument('--ckpt', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--device', default='cuda')
    c = sub.add_parser('pair')
    c.add_argument('--npz', required=True)
    c.add_argument('--out', required=True)
    args = ap.parse_args()
    {'sql': phase_sql, 'ref': phase_ref, 'pair': phase_pair}[args.phase](args)


if __name__ == '__main__':
    sys.exit(main())
