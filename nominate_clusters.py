"""Step 3. Coordinated T-cell score and nomination of candidate regulatory clusters.

Reads the per-window output of slide_greedy_api.py (slide_api_summary.csv) and
produces the 12 candidate clusters that are labelled in the landscape figure
(clusters_rule.csv).

Coordinated score
-----------------
Each 10 bp window carries a directly measured TCF7 log fold change in eight
T-cell RNA-seq tracks. The regulatory T cell track (CL:0000792) was recorded
but never optimised against, and is excluded here. For the remaining seven
populations the window score is

    s(w) = min(x_1 .. x_7)   if every x_i > 0
         = 0                 otherwise

so a window scores above zero only if every T-cell population is predicted to
go up, and is credited only with the weakest of those increases. For display
the score is converted to a percentage change as (exp(s) - 1) * 100.

Cluster rule (the one that produced the 12 labelled clusters)
-------------------------------------------------------------
  1. keep windows with s(w) >= 0.05 lnFC  (~5% predicted increase)
  2. merge kept windows whose starts are <= 200 bp apart into one cluster
  3. discard clusters supported by a single window
  4. pad cluster bounds by 30 bp on each side
  5. rank clusters by their peak single-window score, take the top 12

Alternative rule (--rule rolling)
---------------------------------
A 100 bp rolling mean of s(w) -- 100 bp being the maximum twinPE rewrite
length -- ranked greedily with a minimum separation of 1 kb, following the
approach used at the SORT1 locus. This was the earlier nomination rule and
returns eight clusters, eight of which are also returned by the threshold
rule above. It is kept here for comparison.

Provenance note: the threshold rule was originally applied interactively and
only its output table was saved. This file reconstructs it; `--verify` checks
the reconstruction against the saved clusters_rule.csv and exits non-zero on
any difference.
"""
import argparse
import os

import numpy as np
import pandas as pd

WORK = os.environ.get('TCF7_WORK', os.path.dirname(os.path.abspath(__file__)))

TSS = 134114681

# Seven T-cell populations entering the coordinated score. 'treg' (CL:0000792)
# is present in the summary file but deliberately excluded.
T7 = ['cd8_memory', 'cd8_bulk', 'cd8_naive',
      'cd4_memory', 'cd4_bulk', 'cd4_naive', 'tcell_generic']

SCORE_THRESHOLD = 0.05     # lnFC, step 1
MERGE_GAP = 200            # bp, step 2
MIN_WINDOWS = 2            # step 3, i.e. discard singletons
PAD = 30                   # bp, step 4
N_CLUSTERS = 12            # step 5

ROLLING_WIDTH = 100        # bp, alternative rule
MIN_SEPARATION = 1000      # bp, alternative rule
N_ROLLING = 8


def coordinated_score(summary_csv):
    """Per-window coordinated T-cell score, sorted by genomic position."""
    d = pd.read_csv(summary_csv).sort_values('window_start')
    X = d[[f'measured_{k}' for k in T7]].values
    score = np.where((X > 0).all(axis=1), X.min(axis=1), 0.0)
    return d['window_start'].values, score


def call_clusters(pos, score):
    """Threshold-and-merge rule. Returns every cluster, ranked by peak."""
    keep = score >= SCORE_THRESHOLD
    p, s = pos[keep], score[keep]
    if len(p) == 0:
        return pd.DataFrame()
    breaks = np.flatnonzero(np.diff(p) > MERGE_GAP)
    rows = []
    for g in np.split(np.arange(len(p)), breaks + 1):
        if len(g) < MIN_WINDOWS:
            continue
        peak = float(s[g].max())
        peak_pos = int(p[g][s[g].argmax()])
        rows.append({'start': int(p[g[0]]) - PAD,
                     'end': int(p[g[-1]]) + PAD,
                     'n': len(g),
                     'peak_pos': peak_pos,
                     'kb': round((TSS - peak_pos) / 1000.0, 2),
                     'peak': round(peak, 4),
                     'pct': round((np.exp(peak) - 1) * 100, 1)})
    return (pd.DataFrame(rows)
            .sort_values('peak', ascending=False)
            .reset_index(drop=True))


def call_rolling(pos, score):
    """Rolling-mean rule: greedy peaks of a 100 bp mean, >= 1 kb apart."""
    roll = np.convolve(score, np.ones(ROLLING_WIDTH) / ROLLING_WIDTH, mode='valid')
    rpos = pos[:len(roll)]
    chosen = []
    for i in np.argsort(-roll):
        p = int(rpos[i])
        if all(abs(p - c['peak_pos']) >= MIN_SEPARATION for c in chosen):
            chosen.append({'peak_pos': p,
                           'kb': round((TSS - p) / 1000.0, 2),
                           'rolling_mean': round(float(roll[i]), 5)})
        if len(chosen) == N_ROLLING:
            break
    return pd.DataFrame(chosen)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--summary', default=os.path.join(WORK, 'slide_api_summary.csv'),
                    help='per-window output of slide_greedy_api.py')
    ap.add_argument('--rule', choices=['threshold', 'rolling'], default='threshold')
    ap.add_argument('--out', default=None, help='output CSV (default depends on --rule)')
    ap.add_argument('--verify', metavar='CSV', default=None,
                    help='compare the threshold-rule output against a saved table '
                         'and exit non-zero on any difference')
    args = ap.parse_args()

    pos, score = coordinated_score(args.summary)
    print(f'{len(pos):,} windows | {(score > 0).mean():.1%} with all seven tracks up '
          f'| max {score.max():.4f} lnFC '
          f'({(np.exp(score.max()) - 1) * 100:.1f}%)')

    if args.rule == 'rolling':
        out = args.out or os.path.join(WORK, 'clusters_rolling.csv')
        table = call_rolling(pos, score)
    else:
        out = args.out or os.path.join(WORK, 'clusters_rule.csv')
        table = call_clusters(pos, score)
        print(f'{len(table)} clusters passed the rule; '
              f'taking the top {N_CLUSTERS} by peak score')
        table = table.head(N_CLUSTERS)

    print(table.to_string(index=False))
    table.to_csv(out, index=False)
    print(f'written to {out}')

    if args.verify:
        ref = pd.read_csv(args.verify)
        got = table.reset_index(drop=True)[list(ref.columns)]
        if got.equals(ref.reset_index(drop=True)):
            print(f'VERIFIED: identical to {args.verify}')
        else:
            print(f'MISMATCH against {args.verify}')
            print(ref.compare(got) if ref.shape == got.shape else
                  f'shape {ref.shape} vs {got.shape}')
            raise SystemExit(1)


if __name__ == '__main__':
    main()
