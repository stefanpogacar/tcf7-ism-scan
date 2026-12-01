# In silico mutagenesis scan of the 50 kb upstream of *TCF7*

Code accompanying the MSc thesis chapter on computational nomination of
candidate regulatory elements upstream of *TCF7* in primary human T cells.

This repository contains the pipeline behind the landscape figure: a
saturation in silico mutagenesis (ISM) scan of the 50 kb immediately upstream
of the *TCF7* transcription start site, scored with
[AlphaGenome](https://github.com/google-deepmind/alphagenome), and the rule
used to nominate 12 candidate regulatory clusters from that scan.

![landscape](docs/tcf7_50kb_landscape_12clusters.png)

> Each of 49,991 overlapping 10 bp windows was optimised independently by
> greedy ISM. Plotted is the smallest predicted increase in *TCF7* expression
> shared by all seven T-cell populations, set to zero unless every population
> increased. Labels mark the 12 nominated clusters.

---

## Locus

| | |
|---|---|
| Assembly | GRCh38 / hg38 |
| TSS | chr5:134,114,681 (1-based) |
| Transcript | ENST00000342854.10 / NM_003202.5 — MANE Select, Ensembl canonical, CCDS, appris_principal_2 |
| Scanned region | chr5:134,064,681–134,114,680 (50,000 bp) |

The alternative start at chr5:134,114,645 (ENST00000395029.6,
appris_alternative_2) was deliberately **not** used.

## Pipeline

Run in order. Every script resolves paths relative to itself, or to
`$TCF7_WORK` if that environment variable is set.

| # | Script | Does | Output |
|---|---|---|---|
| 1 | `fetch_upstream_sequence.py` | Pulls the 50 kb of hg38 reference sequence from the UCSC REST API | `tcf7_50kb_upstream.txt` |
| 2 | `slide_greedy_api.py` | The scan: greedy ISM of 49,991 overlapping 10 bp windows via the AlphaGenome API | `slide_api_summary.csv` (+ edit, trace and track-panel tables) |
| 3 | `nominate_clusters.py` | Coordinated T-cell score, then threshold-and-merge cluster calling | `clusters_rule.csv` |
| 4 | `make_12clusters_landscape.py` | The figure above | `tcf7_50kb_landscape_12clusters.png` / `.pdf` |

`slide_greedy_api.bsub` is the LSF submit script used to run step 2 on an HPC
cluster. It re-submits itself until the scan is complete (see below).

`calibration/slide_greedy_calib.py` is a supporting run, not part of the main
pipeline: it executes the same greedy algorithm against a local AlphaGenome
checkpoint on a GPU, instrumented, to measure per-window cost before
committing to the full scan and to quantify the numerical noise floor from
cross-GPU disagreement. It requires the research checkpoint and the
`alphagenome_research` package, and will not run against the public API alone.

## Method in brief

**Windows.** The 50 kb was tiled with 10 bp windows at a 1 bp step, from flush
against the TSS (chr5:134,114,671–134,114,680) walking upstream — 49,991
overlapping windows, each optimised independently.

**Greedy ISM.** Within a window, each round scores every remaining
substitution at every not-yet-fixed position, conditioned on the edits already
accepted in that window, and fixes the best one. All 10 positions are used:
10 rounds, 165 scored substitutions per window.

**No early stopping.** Greedy runs to exhaustion even through rounds where the
best available substitution is negative. In calibration on eight test windows,
stopping at the first non-improving round reduced the recovered effect in
seven of them — once by 4.1× (0.019 → 0.077 lnFC) — because a negative round
is usually a local dip rather than a true optimum. More importantly it
*mis-ranks* windows, so a thresholded first pass cannot be trusted to find the
strongest regions. A 0.003 lnFC noise floor is retained as a reporting flag
only, never as a search rule.

**Direct measurement.** Per-round greedy scores and the effect of the
assembled multi-nucleotide edit are not the same thing. All 10 intermediate
sequences are therefore re-scored directly as a single multi-nucleotide
variant against wild type, and the best *measured* intermediate is the
window's result — not the final round-10 sequence, and not the sum of greedy
scores.

**Model setup.** Every variant is scored in an identical 1 Mb context centred
on the *TCF7* TSS, with the recommended AlphaGenome RNA-seq variant scorer,
taking the gene-level score for *TCF7*. Greedy decides on CD8+ memory T cell
(CL:0000909), the closest available stand-in for a manufactured CAR-T product.

**Tracks.** Eight T-cell RNA-seq tracks are recorded: CD8+ memory
(CL:0000909), CD8+ (CL:0000625), naive CD8+ (CL:0000900), CD4+ (CL:0000624),
CD4+ memory (CL:0000897), naive CD4+ (CL:0000895), generic T cell
(CL:0000084), and regulatory T cell (CL:0000792 — recorded for reference only,
never optimised against and excluded from the score).

**Coordinated score.** For the seven non-Treg tracks,

```
s(w) = min(x_1 .. x_7)  if every x_i > 0
     = 0                otherwise
```

A window scores above zero only if *every* T-cell population is predicted to
go up, and is credited only with the weakest of those increases. 84.9% of
windows score above zero; the maximum is 0.157 lnFC (17.0%) at
chr5:134,103,705. The figure plots `(exp(s) - 1) * 100`.

**Cluster nomination.** Keep windows with `s(w) >= 0.05` lnFC; merge kept
windows whose starts are ≤ 200 bp apart; discard singletons; pad bounds by
30 bp; rank by peak single-window score and take the top 12. This yields 17
clusters, of which the top 12 are carried forward.

`nominate_clusters.py --rule rolling` implements the earlier alternative rule
— a 100 bp rolling mean of `s(w)` (100 bp being the maximum twinPE rewrite
length), ranked greedily with ≥ 1 kb separation, following the approach used
at the *SORT1* locus. It returns eight clusters, all eight of which are also
returned by the threshold rule.

## Scale and runtime

- **49,991** windows × **175** scored sequences = **≈ 8.75 million** variant
  evaluations against the AlphaGenome API.
- 30 concurrent worker threads; results appended incrementally and completed
  windows skipped on restart, so the job is fully resumable.
- Completed in four successive LSF jobs totalling **≈ 146 h** wall time, with
  all 49,991 windows finished and **0** window failures.
- The script stops voluntarily at 45.5 h (below the 47.5 h queue wall), drains
  in-flight windows, flushes and exits 3; the submit script reads that exit
  code and re-queues itself.

## Running it

```bash
python -m venv venv && ./venv/bin/pip install -r requirements.txt

# AlphaGenome API key, read by slide_greedy_api.py
echo 'ALPHAGENOME_API_KEY=your_key_here' > .env

export TCF7_WORK=$PWD
./venv/bin/python fetch_upstream_sequence.py
bsub < slide_greedy_api.bsub          # or: ./venv/bin/python slide_greedy_api.py
./venv/bin/python nominate_clusters.py
./venv/bin/python make_12clusters_landscape.py
```

Step 2 is the expensive one — budget the API quota and wall time above before
starting it. Steps 3 and 4 run in seconds once `slide_api_summary.csv` exists.

## What is not in this repository

- **Result data.** `slide_api_summary.csv` is ~12 MB and the full edit, trace
  and track-panel tables run to several hundred MB; none are committed.
  Available on request.
- **Credentials.** `.env` is gitignored. The API key is read from the
  environment and never appears in the source.
- **Downstream work.** The twinPE construct design, chromatin and conservation
  evidence, and off-target analysis built on these 12 clusters live outside
  this repository.

## Provenance notes

Two deliberate deviations from the code exactly as it ran on the cluster, both
verified:

1. **Paths were parameterised.** Absolute `/work3/...` paths became
   `$TCF7_WORK`-relative. No algorithmic code was changed. The patched
   `make_12clusters_landscape.py` reproduces the published figure PNG
   byte-for-byte, and `fetch_upstream_sequence.py` reproduces the exact 50 kb
   sequence the scan consumed.
2. **`nominate_clusters.py` is a reconstruction.** The cluster rule was
   originally applied interactively and only its output table was saved. The
   script reproduces that saved table exactly; `--verify clusters_rule.csv`
   asserts this and exits non-zero on any difference.

## Citation

AlphaGenome: Avsec et al., *AlphaGenome: advancing regulatory variant effect
prediction with a unified DNA sequence model* (Google DeepMind, 2025).
Model and API: <https://github.com/google-deepmind/alphagenome>

## Licence

MIT — see [LICENSE](LICENSE).
