"""Sliding-window greedy ISM across the 50kb upstream of TCF7, via the AlphaGenome API.

Window is 10bp and steps 1bp at a time, starting flush against the TSS
(chr5:134,114,671-134,114,680) and walking upstream to chr5:134,064,681.
49,991 windows.

Search design, and why it differs from the earlier runs
-------------------------------------------------------
The earlier scripts stopped greedy the moment the best remaining candidate
fell below a threshold. That creates a cliff: local and API scores differ by
~0.001-0.003 on any single variant, so a candidate sitting near the cutoff
stops one search dead while the other runs five more rounds. Measured
directly, that cost 13x -- the local model scored the API's answer at
+0.0956 while its own search ended at +0.0074.

So there is no early stop here. Greedy runs to natural exhaustion (until no
candidate improves at all, or all 10 positions are used), every intermediate
sequence is kept, each one is MEASURED directly against WT, and the best
measured intermediate wins. The 0.003 noise threshold is still applied -- but
as a reporting flag at the end, not as a search rule. Filtering afterwards is
reversible; a cliff inside the search is not.

Greedy decides on CD8+ memory T cells (CL:0000909), the closest available
stand-in for a manufactured CAR-T product. All 8 T-cell tracks are recorded
for the winning sequence, and the full track panel for hits.

Resumable: results are appended and completed windows are skipped on restart.
"""
import concurrent.futures
import os
import sys
import threading
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from alphagenome.data import genome
from alphagenome.models import dna_client
from alphagenome.models import variant_scorers

# Paths. These were absolute cluster paths in the run; for the public
# release they resolve next to this file, or to $TCF7_WORK if set.
# Only these constants were parameterised -- the algorithm is unchanged.
WORK = os.environ.get('TCF7_WORK', os.path.dirname(os.path.abspath(__file__)))

ENV_FILE = os.path.join(WORK, '.env')
SEQ_FILE = os.path.join(WORK, 'tcf7_50kb_upstream.txt')
ORGANISM = dna_client.Organism.HOMO_SAPIENS

GENE_NAME = 'TCF7'
CHROM = 'chr5'
TSS_1BASED = 134114681
UPSTREAM_SPAN = 50_000
WINDOW_WIDTH = 10
REGION_START_1BASED = TSS_1BASED - UPSTREAM_SPAN     # 134064681

DECISION_TRACK = 'CL:0000909 total RNA-seq'          # CD8+ memory T cell
T_CELL_TRACKS = {
    'cd8_memory': 'CL:0000909 total RNA-seq',
    'cd8_bulk': 'CL:0000625 total RNA-seq',
    'cd8_naive': 'CL:0000900 total RNA-seq',
    'cd4_bulk': 'CL:0000624 total RNA-seq',
    'cd4_memory': 'CL:0000897 total RNA-seq',
    'cd4_naive': 'CL:0000895 total RNA-seq',
    'tcell_generic': 'CL:0000084 total RNA-seq',
    'treg': 'CL:0000792 total RNA-seq',              # recorded only, never optimised
}

NOISE_THRESHOLD = 0.003      # reporting flag only -- never stops the search
SEQUENCE_LENGTH = dna_client.SEQUENCE_LENGTH_1MB
N_WORKERS = 30
MAX_RETRIES = 5
FLUSH_EVERY = 25

# The queue kills the job at 47.5h (TERM_RUNLIMIT), which killed python before
# it could return an exit code, so the wrapper never resubmitted. Stop
# voluntarily well before the wall instead: cancel the queued windows, let the
# ~30 in flight drain, flush, and exit 3 so the wrapper can relaunch us.
DEADLINE_HOURS = 45.5

OUT_SUMMARY = os.path.join(WORK, 'slide_api_summary.csv')
OUT_EDITS = os.path.join(WORK, 'slide_api_edits.csv')
OUT_TRACE = os.path.join(WORK, 'slide_api_round_trace.csv')
OUT_PANEL = os.path.join(WORK, 'slide_api_winner_panel.csv')
PANEL_MIN = NOISE_THRESHOLD


def log(m):
    print(m, flush=True)


log('=' * 72)
log('ALPHAGENOME API CLIENT')
log('=' * 72)
load_dotenv(ENV_FILE)
_key = os.environ.get('ALPHAGENOME_API_KEY')
if not _key:
    sys.exit(f'ALPHAGENOME_API_KEY not found in {ENV_FILE}')
log(f'api key loaded ({len(_key)} chars)')
model = dna_client.create(_key)
scorer = variant_scorers.RECOMMENDED_VARIANT_SCORERS['RNA_SEQ']

full_seq = open(SEQ_FILE).read().strip()
assert len(full_seq) == UPSTREAM_SPAN, f'expected {UPSTREAM_SPAN}, got {len(full_seq)}'

tss_point = genome.Interval(chromosome=CHROM, start=TSS_1BASED - 1,
                            end=TSS_1BASED, strand='+')
INTERVAL = tss_point.resize(SEQUENCE_LENGTH)
log(f'context        : {INTERVAL} ({SEQUENCE_LENGTH:,} bp)')
log(f'decision track : {DECISION_TRACK}')
log('search         : greedy to exhaustion, no early stop')
log('answer         : best DIRECTLY MEASURED intermediate')
log(f'noise flag     : {NOISE_THRESHOLD} (reporting only)')
log(f'workers        : {N_WORKERS}')


def _retry(fn, *a, **kw):
    last = None
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*a, **kw)
        except Exception as e:
            last = e
            time.sleep(3 * (2 ** attempt))
    raise last


def _tidy(adata):
    adata.uns.setdefault('variant_scorer', scorer)
    t = variant_scorers.tidy_anndata(adata)
    return t, ('raw_score' if 'raw_score' in t.columns else 'score')


def score_ism_round(ism_interval, interval_variant):
    """Score every remaining substitution in the window on the decision track."""
    res = _retry(model.score_ism_variants,
                 interval=INTERVAL, ism_interval=ism_interval,
                 variant_scorers=[scorer], organism=ORGANISM,
                 interval_variant=interval_variant, progress_bar=False)
    rows = []
    for group in res:
        for adata in group:
            variant = adata.uns.get('variant')
            t, col = _tidy(adata)
            sel = t[(t['gene_name'] == GENE_NAME)
                    & (t['track_name'] == DECISION_TRACK)]
            if sel.empty:
                continue
            rows.append({'position': variant.position,
                         'alt': variant.alternate_bases,
                         'lfc': float(sel.iloc[0][col])})
    return pd.DataFrame(rows)


def measure(window_start_1based, wt_seq, alt_seq):
    """Direct measurement of a whole rewritten window vs WT."""
    if alt_seq == wt_seq:
        return {k: 0.0 for k in T_CELL_TRACKS}, None
    variant = genome.Variant(chromosome=CHROM, position=window_start_1based,
                             reference_bases=wt_seq, alternate_bases=alt_seq)
    res = _retry(model.score_variant, interval=INTERVAL, variant=variant,
                 variant_scorers=[scorer], organism=ORGANISM)
    out, panel = {}, None
    for adata in res:
        t, col = _tidy(adata)
        t7 = t[t['gene_name'] == GENE_NAME]
        if t7.empty:
            continue
        lookup = dict(zip(t7['track_name'], t7[col]))
        for key, name in T_CELL_TRACKS.items():
            if name in lookup:
                out[key] = float(lookup[name])
        panel = t7[['track_name', col]].rename(columns={col: 'lfc'})
    return out, panel


def do_window(ws):
    """Greedy to exhaustion, measure every intermediate, return the best."""
    off = ws - REGION_START_1BASED
    wt = full_seq[off:off + WINDOW_WIDTH]
    w0 = ws - 1
    ism_interval = genome.Interval(chromosome=CHROM, start=w0,
                                   end=w0 + WINDOW_WIDTH, strand='+')
    current = list(wt)
    fixed = set()
    edits = []
    intermediates = []                      # sequence after each accepted edit

    for _ in range(WINDOW_WIDTH):
        iv = None
        if fixed:
            iv = genome.Variant(chromosome=CHROM, position=ws,
                                reference_bases=wt,
                                alternate_bases=''.join(current))
        pv = score_ism_round(ism_interval, iv)
        if pv.empty:
            break
        pv['offset'] = pv['position'] - ws
        cand = pv[~pv['offset'].isin(fixed)]
        if cand.empty:
            break
        # NO STOP RULE. Measured on 8 windows, quitting at the first negative
        # round cost 7 of them -- one by 4.1x (0.019 -> 0.077) -- because a
        # negative round is often a dip, not a wall, and the round after it
        # climbs again. Worse, it mis-RANKS windows, so a cheap first pass
        # cannot be trusted to pick the winners. So take the best candidate
        # every round even when it is negative, run all 10 rounds, and let the
        # direct measurement below decide which intermediate actually wins.
        best = cand.loc[cand['lfc'].idxmax()]
        lfc = float(best['lfc'])
        o = int(best['offset'])
        edits.append({'window_start': ws, 'round': len(edits) + 1,
                      'position': ws + o, 'offset': o,
                      'ref': current[o], 'alt': best['alt'], 'lfc': lfc})
        current[o] = best['alt']
        fixed.add(o)
        intermediates.append(''.join(current))

    # Measure every intermediate directly; the best one is the answer.
    best_seq, best_tracks, best_panel, best_val, best_round = wt, {}, None, 0.0, 0
    trace = []
    for i, seq in enumerate(intermediates, start=1):
        tracks, panel = measure(ws, wt, seq)
        val = tracks.get('cd8_memory', np.nan)
        trace.append({'window_start': ws, 'round': i, 'sequence': seq,
                      'measured_cd8_memory': val})
        if not np.isnan(val) and val > best_val:
            best_seq, best_tracks, best_panel, best_val, best_round = \
                seq, tracks, panel, val, i

    row = {'window_start': ws, 'wt_sequence': wt,
           'best_sequence': best_seq, 'best_at_round': best_round,
           'n_rounds_run': len(intermediates),
           'final_sequence': intermediates[-1] if intermediates else wt,
           'summed_lfc': sum(e['lfc'] for e in edits),
           'passes_noise_flag': bool(best_val > NOISE_THRESHOLD)}
    for key in T_CELL_TRACKS:
        row[f'measured_{key}'] = best_tracks.get(key, 0.0)
    return row, edits, best_panel, trace


# ------------------------------------------------------------------ window list
window_starts = [TSS_1BASED - WINDOW_WIDTH - i
                 for i in range(UPSTREAM_SPAN - WINDOW_WIDTH + 1)]
assert window_starts[0] == 134114671 and window_starts[-1] == REGION_START_1BASED
TOTAL = len(window_starts)

done = set()
if os.path.exists(OUT_SUMMARY):
    done = set(pd.read_csv(OUT_SUMMARY, usecols=['window_start'])['window_start'])
todo = [w for w in window_starts if w not in done]
log('')
log(f'windows total {TOTAL:,} | already done {len(done):,} | to do {len(todo):,}')
if not todo:
    log('nothing to do -- all windows complete.')
    sys.exit(0)


def append(path, df):
    df.to_csv(path, mode='a', header=not os.path.exists(path), index=False)


summ_buf, edit_buf, trace_buf, panel_buf = [], [], [], []
write_lock = threading.Lock()
n_done = 0
n_failed = 0
t_start = time.time()


def flush():
    if summ_buf:
        append(OUT_SUMMARY, pd.DataFrame(summ_buf)); summ_buf.clear()
    if edit_buf:
        append(OUT_EDITS, pd.concat(edit_buf, ignore_index=True)); edit_buf.clear()
    if trace_buf:
        append(OUT_TRACE, pd.concat(trace_buf, ignore_index=True)); trace_buf.clear()
    if panel_buf:
        append(OUT_PANEL, pd.concat(panel_buf, ignore_index=True)); panel_buf.clear()


log('')
log('=' * 72)
log('RUNNING')
log('=' * 72)
deadline = t_start + DEADLINE_HOURS * 3600
hit_deadline = False
log(f'deadline       : {DEADLINE_HOURS}h (queue wall is 47.5h)')
with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
    futures = {ex.submit(do_window, ws): ws for ws in todo}
    for fut in concurrent.futures.as_completed(futures):
        if time.time() > deadline:
            hit_deadline = True
            n_cancelled = sum(f.cancel() for f in futures)
            log(f'deadline reached -- cancelled {n_cancelled:,} queued windows, '
                f'draining the ones in flight')
            break
        ws = futures[fut]
        try:
            row, edits, panel, trace = fut.result()
        except Exception as e:
            with write_lock:
                n_failed += 1
            log(f'window {ws} FAILED: {type(e).__name__}: {str(e)[:120]}')
            continue
        with write_lock:
            summ_buf.append(row)
            if edits:
                edit_buf.append(pd.DataFrame(edits))
            if trace:
                trace_buf.append(pd.DataFrame(trace))
            if panel is not None and row['measured_cd8_memory'] > PANEL_MIN:
                p = panel.copy()
                p['window_start'] = ws
                panel_buf.append(p)
            n_done += 1
            cur = n_done
            if cur % FLUSH_EVERY == 0 or cur == len(todo):
                flush()
                el = time.time() - t_start
                rate = cur / el
                eta = (len(todo) - cur) / rate if rate else float('nan')
                log(f'[{cur:,}/{len(todo):,}] {ws} {row["wt_sequence"]}->'
                    f'{row["best_sequence"]} best@{row["best_at_round"]}'
                    f'/{row["n_rounds_run"]} measured={row["measured_cd8_memory"]:+.5f} '
                    f'| {el/3600:.2f}h | {rate*3600:.0f} win/h '
                    f'| ETA {eta/3600:.1f}h | failed={n_failed}')

with write_lock:
    flush()

log('')
log(f'stopped {"at deadline" if hit_deadline else "naturally"} after '
    f'{n_done:,} windows in {(time.time()-t_start)/3600:.2f}h ({n_failed} failed)')
total_complete = len(done) + n_done
log(f'total complete: {total_complete:,}/{TOTAL:,}')

# Exit code tells the job wrapper whether to resubmit itself:
#   0 = everything finished, stop
#   3 = progress made but work remains, resubmit
#   1 = no progress made, something is wrong -- do NOT loop
if total_complete >= TOTAL:
    log('ALL WINDOWS COMPLETE.')
    sys.exit(0)
if n_done == 0:
    log('NO PROGRESS THIS RUN -- not resubmitting, investigate.')
    sys.exit(1)
log(f'{TOTAL - total_complete:,} windows remain -- wrapper will resubmit.')
sys.exit(3)
