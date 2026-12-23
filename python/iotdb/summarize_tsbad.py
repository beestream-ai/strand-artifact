"""Summarises validate_tsbad.py against ref_vus.py: per detector, score agreement and VUS differences.

    python summarize_tsbad.py VALIDATION.csv REF_VUS.csv
"""
import sys

import pandas as pd


def main():
    v = pd.read_csv(sys.argv[1]).drop(columns=['ref_vus_pr', 'ref_vus_roc'])
    r = pd.read_csv(sys.argv[2])[['file', 'detector', 'vus_pr', 'vus_roc', 'vus_s']]
    m = v.merge(r, on=['file', 'detector'], suffixes=('', '_ref'))
    m['d_pr'] = (m.vus_pr - m.vus_pr_ref).abs()
    m['d_roc'] = (m.vus_roc - m.vus_roc_ref).abs()
    g = m.groupby('detector', sort=False).agg(
        files=('file', 'count'), corr_min=('corr', 'min'), corr_median=('corr', 'median'),
        rel_diff_max=('max_rel_diff', 'max'), vus_pr_mean=('vus_pr', 'mean'), ref_vus_pr_mean=('vus_pr_ref', 'mean'),
        d_pr_max=('d_pr', 'max'), d_roc_max=('d_roc', 'max'))
    pd.set_option('display.width', 200)
    print(g.to_string(float_format=lambda x: f'{x:.3g}'))
    print()
    print(m[['file', 'detector', 'n', 'corr', 'vus_pr', 'vus_pr_ref', 'd_pr']].to_string(index=False, float_format=lambda x: f'{x:.6f}'))


if __name__ == '__main__':
    main()
