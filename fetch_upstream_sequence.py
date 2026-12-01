"""Step 1. Fetch the 50 kb of hg38 reference sequence upstream of the TCF7 TSS.

The TSS is chr5:134,114,681 (1-based), the txStart of the MANE Select
transcript ENST00000342854.10 / NM_003202.5 (tags: MANE_Select,
Ensembl_canonical, CCDS, appris_principal_2) as annotated in the UCSC
ncbiRefSeqCurated and knownGene tracks, confirmed against the live UCSC API.
Do NOT use 134,114,645: that is the txStart of ENST00000395029.6, a
non-canonical alternative isoform (tag: appris_alternative_2).

This writes chr5:134,064,681-134,114,680 as a bare 50,000-character uppercase
string, which is what slide_greedy_api.py reads.

Provenance note: during the project the sequence was fetched by the
fetch_region_sequence() helper inside the first tiled-ISM script. That helper
is reproduced here unchanged as a standalone step so the pipeline starts from
a single runnable file.
"""
import json
import os
import urllib.request

CHROM = 'chr5'
TSS_1BASED = 134114681
UPSTREAM_SPAN = 50_000
REGION_START_1BASED = TSS_1BASED - UPSTREAM_SPAN   # 134064681
REGION_END_1BASED = TSS_1BASED - 1                 # 134114680

WORK = os.environ.get('TCF7_WORK', os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(WORK, 'tcf7_50kb_upstream.txt')


def fetch_region_sequence(region_start_1based, region_end_1based):
    start0 = region_start_1based - 1
    end0 = region_end_1based
    url = (
        'https://api.genome.ucsc.edu/getData/sequence?genome=hg38;'
        f'chrom={CHROM};start={start0};end={end0}'
    )
    with urllib.request.urlopen(url) as resp:
        return json.load(resp)['dna'].upper()


if __name__ == '__main__':
    seq = fetch_region_sequence(REGION_START_1BASED, REGION_END_1BASED)
    assert len(seq) == UPSTREAM_SPAN, f'expected {UPSTREAM_SPAN}, got {len(seq)}'
    assert set(seq) <= set('ACGTN'), 'unexpected characters in sequence'
    with open(OUT, 'w') as fh:
        fh.write(seq)
    print(f'{CHROM}:{REGION_START_1BASED:,}-{REGION_END_1BASED:,} (hg38)')
    print(f'{len(seq):,} bp written to {OUT}')
