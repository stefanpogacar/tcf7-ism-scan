"""Calibration: sliding-window (1bp step) greedy ISM on the A100.

Runs the SAME greedy algorithm as the API script
(ism_greedy_tiled_50kb_upstream_tcf7.py) -- same 1Mb context, same
CL:0000625 track, same RECOMMENDED RNA_SEQ scorer, same stop rule --
but on a handful of 1bp-step sliding windows, fully instrumented, so we
can extrapolate the cost of the full 49,991-window run.
"""
import os
import subprocess
import sys
import time

import jax
import numpy as np
import pandas as pd

from alphagenome.data import genome
from alphagenome.models import dna_client
from alphagenome.models import dna_model as base_dna_model
from alphagenome.models import dna_output
from alphagenome.models import variant_scorers
from alphagenome_research.model import dna_model as ag_model

# Paths parameterised for the public release; logic unchanged.
WORK = os.environ.get('TCF7_WORK', os.path.dirname(os.path.abspath(__file__)))

CHECKPOINT_PATH = os.environ.get(
    'ALPHAGENOME_CHECKPOINT', os.path.join(WORK, 'weights', 'alphagenome-all-folds'))
SEQ_FILE = os.path.join(WORK, 'tcf7_50kb_upstream.txt')
ORGANISM = base_dna_model.Organism.HOMO_SAPIENS

GENE_NAME = 'TCF7'
TARGET_TRACK = 'CL:0000625 total RNA-seq'
CHROM = 'chr5'
TSS_1BASED = 134114681
UPSTREAM_SPAN = 50_000
WINDOW_WIDTH = 10
REGION_START_1BASED = TSS_1BASED - UPSTREAM_SPAN

N_CAL_WINDOWS = 20          # sliding windows to time
TOTAL_SLIDING_WINDOWS = 49_991

# Numerical noise floor, derived from cross-GPU disagreement on the validated
# 30-variant run (max spread ~0.0015 between A100/A10/A40/L40S). The greedy
# stop rule below stays at lfc<=0 so timings stay comparable to the API run;
# a stricter threshold only changes WHEN greedy stops, never which edit it
# picks, so the strict result is a prefix of the loose one and is recovered
# exactly by truncation.
NOISE_THRESHOLD = 0.002

OUT_CSV = os.path.join(WORK, 'slide_greedy_calib_results.csv')
OUT_TIMING = os.path.join(WORK, 'slide_greedy_calib_timing.csv')
OUT_TRACKS = os.path.join(WORK, 'slide_greedy_calib_tcf7_all_tracks.csv')
OUT_GENES = os.path.join(WORK, 'slide_greedy_calib_all_genes_cd8t.csv')

print('=' * 72)
print('ENVIRONMENT')
print('=' * 72)
print('jax:', jax.__version__, '| backend:', jax.default_backend(), '|', jax.devices())
try:
    smi = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
         '--format=csv,noheader'],
        capture_output=True, text=True, timeout=30, check=True)
    print('gpu:', smi.stdout.strip())
except Exception as e:
    print('nvidia-smi failed:', e)

print()
print('=' * 72)
print('LOADING MODEL')
print('=' * 72)
t0 = time.time()
model = ag_model.create(CHECKPOINT_PATH)
load_s = time.time() - t0
print(f'model load: {load_s:.1f}s')

metadata = model.output_metadata(ORGANISM)
rna_meta = metadata.get(dna_output.OutputType.RNA_SEQ)
df_tracks = rna_meta if isinstance(rna_meta, pd.DataFrame) else rna_meta.metadata
matches = df_tracks[df_tracks['ontology_curie'] == 'CL:0000625']
if matches.empty:
    sys.exit('CD8+ track not found')
print('track rows matching CL:0000625:')
print(matches[['name', 'strand', 'Assay title']].to_string())
print('USING TRACK NAME FILTER:', TARGET_TRACK)

full_seq = open(SEQ_FILE).read().strip()
assert len(full_seq) == UPSTREAM_SPAN, len(full_seq)

tss_point = genome.Interval(chromosome=CHROM, start=TSS_1BASED - 1,
                            end=TSS_1BASED, strand='+')
INTERVAL = tss_point.resize(dna_client.SEQUENCE_LENGTH_1MB)
scorer = variant_scorers.RECOMMENDED_VARIANT_SCORERS['RNA_SEQ']
print('context interval:', INTERVAL)

call_times = []
call_nvariants = []


def score_call(ism_interval, interval_variant):
    """One score_ism_variants call -> tidy DataFrame of TCF7/CD8+ lfc."""
    t = time.time()
    res = model.score_ism_variants(
        interval=INTERVAL,
        ism_interval=ism_interval,
        variant_scorers=[scorer],
        organism=ORGANISM,
        interval_variant=interval_variant,
    )
    dt = time.time() - t
    rows = []
    for group in res:
        for adata in group:
            adata.uns.setdefault('variant_scorer', scorer)
            variant = adata.uns.get('variant')
            tidy = variant_scorers.tidy_anndata(adata)
            sel = tidy[(tidy['gene_name'] == GENE_NAME)
                       & (tidy['track_name'] == TARGET_TRACK)]
            if sel.empty:
                continue
            col = 'raw_score' if 'raw_score' in sel.columns else 'score'
            rows.append({'position': variant.position,
                         'ref': variant.reference_bases,
                         'alt': variant.alternate_bases,
                         'lfc': float(sel.iloc[0][col])})
    df = pd.DataFrame(rows)
    call_times.append(dt)
    call_nvariants.append(len(df))
    return df, dt


verify_times = []
tcf7_track_rows = []
gene_rows = []


def measure_vs_wt(window_start_1based, wt_seq, alt_seq, label):
    """Directly score a full multi-base window replacement against WT.

    This is the check the API pipeline never did: cumulative_lfc there was a
    SUM of per-round scores, never measured. Returns the CD8+ lfc and stashes
    the full track panel (all tracks for TCF7) and the full gene panel (all
    genes for the CD8+ track) for later specificity analysis.
    """
    if alt_seq == wt_seq:
        return 0.0
    w0 = window_start_1based - 1
    variant = genome.Variant(chromosome=CHROM, position=w0 + 1,
                             reference_bases=wt_seq, alternate_bases=alt_seq)
    t = time.time()
    res = model.score_variant(interval=INTERVAL, variant=variant,
                              variant_scorers=[scorer], organism=ORGANISM)
    verify_times.append(time.time() - t)

    cd8 = np.nan
    for adata in res:
        adata.uns.setdefault('variant_scorer', scorer)
        tidy = variant_scorers.tidy_anndata(adata)
        col = 'raw_score' if 'raw_score' in tidy.columns else 'score'

        t7 = tidy[tidy['gene_name'] == GENE_NAME].copy()
        if not t7.empty:
            t7['window_start'] = window_start_1based
            t7['which'] = label
            tcf7_track_rows.append(t7[['window_start', 'which', 'gene_name',
                                       'track_name', col]])
            hit = t7[t7['track_name'] == TARGET_TRACK]
            if not hit.empty:
                cd8 = float(hit.iloc[0][col])

        g = tidy[tidy['track_name'] == TARGET_TRACK].copy()
        if not g.empty:
            g['window_start'] = window_start_1based
            g['which'] = label
            gene_rows.append(g[['window_start', 'which', 'gene_name',
                                'track_name', col]])
    return cd8


def truncate_at_noise(edits, wt_seq, threshold=NOISE_THRESHOLD):
    """Sequence the greedy would have produced with a noise-aware stop rule."""
    seq = list(wt_seq)
    kept = 0
    for e in edits:
        if e['lfc'] <= threshold:
            break
        seq[e['offset']] = e['alt']
        kept += 1
    return ''.join(seq), kept


def greedy_window(window_start_1based, wt_seq):
    w0 = window_start_1based - 1
    ism_interval = genome.Interval(chromosome=CHROM, start=w0,
                                   end=w0 + WINDOW_WIDTH, strand='+')
    current = list(wt_seq)
    fixed = set()
    edits = []
    for _ in range(WINDOW_WIDTH):
        if fixed:
            iv = genome.Variant(chromosome=CHROM, position=w0 + 1,
                                reference_bases=wt_seq,
                                alternate_bases=''.join(current))
        else:
            iv = None
        per_variant, _ = score_call(ism_interval, iv)
        if per_variant.empty:
            break
        per_variant['offset'] = per_variant['position'] - (w0 + 1)
        cand = per_variant[~per_variant['offset'].isin(fixed)]
        if cand.empty:
            break
        best = cand.loc[cand['lfc'].idxmax()]
        lfc = float(best['lfc'])
        if lfc <= 0:
            break
        off = int(best['offset'])
        edits.append({'window_start': window_start_1based,
                      'round': len(edits) + 1,
                      'position': w0 + 1 + off, 'offset': off,
                      'ref': current[off], 'alt': best['alt'], 'lfc': lfc})
        current[off] = best['alt']
        fixed.add(off)
    return {'window_start': window_start_1based,
            'wt_sequence': wt_seq,
            'final_sequence': ''.join(current),
            'n_edits': len(edits),
            'cumulative_lfc': sum(e['lfc'] for e in edits)}, edits


print()
print('=' * 72)
print(f'SLIDING GREEDY on {N_CAL_WINDOWS} windows (1bp step, from TSS upstream)')
print('=' * 72)
# Sample windows so the timing is representative of the WHOLE 50kb, not just
# the promoter. Promoter windows accept ~3x more greedy rounds than average
# (7 edits at 134114671 vs 2.46 mean in the API run), so a promoter-only
# sample would badly overestimate per-window cost.
#   - first 5: flush against the TSS (gives a direct check vs the API run)
#   - next 15: evenly spread across the remaining 50kb
first_start = TSS_1BASED - WINDOW_WIDTH            # 134114671
last_start = REGION_START_1BASED                   # 134064681
n_anchor = 5
anchors = [first_start - i for i in range(n_anchor)]
spread = np.linspace(first_start - n_anchor, last_start,
                     N_CAL_WINDOWS - n_anchor).round().astype(int).tolist()
starts = anchors + spread
print(f'sampling {len(starts)} windows: {n_anchor} at the TSS + '
      f'{len(spread)} spread across the 50kb')
summaries, all_edits = [], []
t_run = time.time()
for i, ws in enumerate(starts):
    off = ws - REGION_START_1BASED
    wt = full_seq[off:off + WINDOW_WIDTH]
    n_before = len(call_times)
    t_w = time.time()
    summ, ed = greedy_window(ws, wt)
    greedy_s = time.time() - t_w

    # --- the checks the API run never did ---
    trunc_seq, n_kept = truncate_at_noise(ed, wt)
    summ['measured_final_lfc'] = measure_vs_wt(ws, wt, summ['final_sequence'], 'final')
    summ['noise_trunc_sequence'] = trunc_seq
    summ['n_edits_above_noise'] = n_kept
    summ['measured_trunc_lfc'] = measure_vs_wt(ws, wt, trunc_seq, 'noise_truncated')
    summ['sum_minus_measured'] = summ['cumulative_lfc'] - summ['measured_final_lfc']

    summaries.append(summ)
    all_edits.extend(ed)
    print(f'[{i+1:2d}/{N_CAL_WINDOWS}] start={ws} {wt} -> {summ["final_sequence"]} '
          f'| edits={summ["n_edits"]} (>noise {n_kept}) '
          f'| SUM={summ["cumulative_lfc"]:.5f} MEASURED={summ["measured_final_lfc"]:.5f} '
          f'trunc={summ["measured_trunc_lfc"]:.5f} '
          f'| calls={len(call_times)-n_before} greedy={greedy_s:.1f}s', flush=True)
run_s = time.time() - t_run

sdf = pd.DataFrame(summaries)
sdf.to_csv(OUT_CSV, index=False)
pd.DataFrame({'call_s': call_times, 'n_variants': call_nvariants}).to_csv(OUT_TIMING, index=False)
if tcf7_track_rows:
    pd.concat(tcf7_track_rows, ignore_index=True).to_csv(OUT_TRACKS, index=False)
if gene_rows:
    pd.concat(gene_rows, ignore_index=True).to_csv(OUT_GENES, index=False)

print()
print('=' * 72)
print('SUM vs MEASURED  (does cumulative_lfc mean anything?)')
print('=' * 72)
ok = sdf.dropna(subset=['measured_final_lfc'])
if len(ok):
    r = ok['cumulative_lfc'].corr(ok['measured_final_lfc'])
    ratio = (ok['cumulative_lfc'] / ok['measured_final_lfc']).replace(
        [np.inf, -np.inf], np.nan).dropna()
    print(f'windows compared      : {len(ok)}')
    print(f'mean summed lfc       : {ok["cumulative_lfc"].mean():.5f}')
    print(f'mean MEASURED lfc     : {ok["measured_final_lfc"].mean():.5f}')
    print(f'Pearson r             : {r:.4f}')
    print(f'ratio sum/measured    : median {ratio.median():.2f}  '
          f'min {ratio.min():.2f}  max {ratio.max():.2f}')
    print(f'sign disagreements    : {int((np.sign(ok["cumulative_lfc"]) != np.sign(ok["measured_final_lfc"])).sum())}/{len(ok)}')
    print()
    print('  ratio ~1.0  -> summing was valid, your API ranking stands')
    print('  ratio >>1   -> sums are inflated, ranking must be redone from')
    print('                 measured values (final_sequence already saved)')
    print()
    print(ok[['window_start', 'n_edits', 'n_edits_above_noise', 'cumulative_lfc',
              'measured_final_lfc', 'measured_trunc_lfc']].to_string(index=False))
print()
print('=' * 72)
print('NOISE-THRESHOLD EFFECT')
print('=' * 72)
print(f'threshold used        : {NOISE_THRESHOLD}')
print(f'mean edits (lfc>0)    : {sdf["n_edits"].mean():.2f}')
print(f'mean edits (>noise)   : {sdf["n_edits_above_noise"].mean():.2f}')
print(f'windows losing edits  : {int((sdf["n_edits_above_noise"] < sdf["n_edits"]).sum())}/{len(sdf)}')
print(f'mean measured, final  : {sdf["measured_final_lfc"].mean():.5f}')
print(f'mean measured, trunc  : {sdf["measured_trunc_lfc"].mean():.5f}')

print()
print('=' * 72)
print('TIMING')
print('=' * 72)
ct = np.array(call_times)
nv = np.array(call_nvariants)
print(f'model load           : {load_s:.1f}s')
print(f'first call (w/ JIT)  : {ct[0]:.1f}s')
steady = ct[1:]
steady_nv = nv[1:]
print(f'steady-state call    : mean {steady.mean():.2f}s  median {np.median(steady):.2f}s  '
      f'min {steady.min():.2f}s  max {steady.max():.2f}s')
print(f'variants per call    : mean {steady_nv.mean():.1f}')
per_variant = steady.sum() / steady_nv.sum()
print(f'PER-VARIANT          : {per_variant:.4f}s')
print(f'total greedy calls   : {len(ct)}   variants: {nv.sum()}')
vt = np.array(verify_times) if verify_times else np.array([0.0])
print(f'verification calls   : {len(verify_times)}  mean {vt.mean():.2f}s  '
      f'total {vt.sum():.1f}s')
greedy_only_s = ct.sum()
print(f'wall for {N_CAL_WINDOWS} windows : {run_s/60:.2f} min total '
      f'({run_s/N_CAL_WINDOWS:.1f}s per window incl. verification)')
print(f'  greedy only        : {greedy_only_s/N_CAL_WINDOWS:.1f}s per window')
print(f'  verification only  : {vt.sum()/N_CAL_WINDOWS:.1f}s per window')

print()
print('=' * 72)
print('EXTRAPOLATION TO FULL SLIDING RUN')
print('=' * 72)
print(f'windows              : {TOTAL_SLIDING_WINDOWS:,}')
print(f'est. variant scores  : {int(nv.sum()/N_CAL_WINDOWS*TOTAL_SLIDING_WINDOWS):,}')

# Most reliable estimate: per-variant time (near-constant, sample-independent)
# multiplied by the exact variant count implied by the API run's edit-count
# distribution across all 5,000 windows, scaled 10x for the 1bp step.
API_TOTAL_VARIANTS = 4_366_193
unbiased_s = per_variant * API_TOTAL_VARIANTS
print()
print(f'*** UNBIASED ESTIMATE (per-variant time x API-derived workload) ***')
print(f'    workload         : {API_TOTAL_VARIANTS:,} variant scores')
print(f'    single-GPU       : {unbiased_s/3600:.1f} GPU-hours = '
      f'{unbiased_s/86400:.2f} GPU-days')
print(f'    72h jobs needed  : {unbiased_s/3600/72:.1f}')
for n in (4, 8, 16):
    print(f'    across {n:2d} GPUs   -> {unbiased_s/86400/n:.2f} days wall')
print(f'    vs API (~50h wall with 15 workers): '
      f'{unbiased_s/3600/50:.1f}x the API wall time on 1 GPU')
for label, per_window_s in (('greedy only', greedy_only_s / N_CAL_WINDOWS),
                            ('greedy + verification', run_s / N_CAL_WINDOWS)):
    total_s = per_window_s * TOTAL_SLIDING_WINDOWS
    print(f'\n  [{label}]  {per_window_s:.1f}s/window')
    print(f'    single-GPU     : {total_s/3600:.1f} GPU-hours = {total_s/86400:.2f} GPU-days')
    print(f'    72h jobs needed: {total_s/3600/72:.1f}')
    for n in (4, 8, 16):
        print(f'    across {n:2d} GPUs  -> {total_s/86400/n:.2f} days wall')
print()
print('For reference, your API run did the 5,000-window version in ~5h '
      'with 15 workers; the sliding version there would be ~50h.')
print('Saved:', OUT_CSV, '|', OUT_TIMING)
