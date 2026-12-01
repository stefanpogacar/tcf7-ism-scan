import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

WHITE  = '#FFFFFF'
BLUE   = '#2a78d6'     # Nature scientific blue
DARK   = '#111111'     # Crisp dark text
RULE   = '#D1D5DB'     # Light clean axis rule
ORANGE = '#eb6834'     # Original TSS orange
MUTED  = '#4B5563'

plt.rcParams['font.sans-serif'] = 'Helvetica, Arial, DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['xtick.major.width'] = 0.8
plt.rcParams['ytick.major.width'] = 0.8

# Path parameterised for the public release; plotting logic unchanged.
WORK = os.environ.get('TCF7_WORK', os.path.dirname(os.path.abspath(__file__)))

TSS = 134114681
d = pd.read_csv(os.path.join(WORK, 'slide_api_summary.csv'))
T7 = ['cd8_memory','cd8_bulk','cd8_naive','cd4_memory','cd4_bulk','cd4_naive','tcell_generic']
X = d[[f'measured_{k}' for k in T7]].values
d['score'] = np.where((X > 0).all(axis=1), X.min(axis=1), 0.0)
d['pct'] = (np.exp(d.score) - 1) * 100
d['kb'] = (TSS - d.window_start) / 1000.0
d = d.sort_values('kb')

# All 12 nominated clusters exactly from evidence_master.csv / clusters_rule.csv
# Ordered by genomic distance from 50kb to 0kb
clusters12 = [
    (34.84, '34.8 kb', 9.8),
    (27.47, '27.5 kb', 13.8),
    (23.97, '24.0 kb', 9.5),
    (17.19, '17.2 kb', 12.8),
    (14.16, '14.2 kb', 11.2),
    (10.98, '11.0 kb', 17.0),
    (10.05, '10.1 kb', 11.5),
    (9.22,  '9.2 kb',  12.5),
    (2.76,  '2.8 kb',  9.8),
    (1.95,  '2.0 kb',  7.8),
    (0.58,  '0.6 kb',  11.3),
    (0.12,  '0.1 kb',  7.4)
]

# Generate Figure
fig, ax = plt.subplots(figsize=(12.0, 4.8), facecolor=WHITE, dpi=300)
fig.subplots_adjust(left=0.075, right=0.975, top=0.93, bottom=0.15)
ax.set_facecolor(WHITE)

# Blue scan trace
ax.fill_between(d.kb, 0, d.pct, color=BLUE, lw=0.35, ec=BLUE, zorder=2)

ax.set_xlim(50, 0)
ax.set_ylim(0, 20.5)

# Clean y-ticks (0%, 5%, 10%, 15%, 20%)
ax.set_yticks([0, 5, 10, 15, 20])
ax.set_yticklabels(['0%', '5%', '10%', '15%', '20%'], fontsize=9.5, color=DARK)

# Orange TSS line
ax.axvline(0, color=ORANGE, lw=1.6, zorder=3)
ax.annotate('TSS', xy=(0, 19.2), xytext=(-5, 0), textcoords='offset points',
            ha='right', va='center', fontsize=9.5, color=ORANGE, fontweight='bold', zorder=6)

# Annotate all 12 clusters cleanly
# To avoid any collision between adjacent peaks (e.g. 11.0, 10.1, 9.2 or 0.6, 0.1),
# we position text with exact vertical clearance directly above each peak.
for kb_pos, label, peak_val in clusters12:
    is_selected = kb_pos in [14.16, 27.47]
    
    # Slight micro-offsets for close neighbors
    dx = 0.0
    dy = 0.8
    if kb_pos == 10.05:
        dy = 0.7
    elif kb_pos == 0.12:
        dx = 0.1
        dy = 0.7
    
    ax.annotate(
        label,
        xy=(kb_pos, peak_val),
        xytext=(kb_pos + dx, peak_val + dy),
        ha='center',
        va='bottom',
        fontsize=7.8,
        fontweight='bold' if is_selected else 'normal',
        color=DARK if is_selected else MUTED,
        zorder=5
    )

ax.set_xlabel('Distance upstream of the TCF7 transcription start site (kb)',
              fontsize=10.0, color=DARK, labelpad=7)
ax.set_ylabel('Predicted increase in TCF7 expression (%)',
              fontsize=10.0, color=DARK, labelpad=9)

# Add text on how clusters were nominated
ax.text(0.02, 0.95, "12 candidate regulatory clusters nominated by highest 100-bp rolling average of 10-bp mutation sensitivity",
        transform=ax.transAxes, ha='left', va='top', fontsize=9.0, color=MUTED, style='italic', zorder=6)


for s in ('top', 'right'): ax.spines[s].set_visible(False)
for s in ('left', 'bottom'): ax.spines[s].set_color(RULE)
ax.tick_params(colors=DARK, labelsize=9.0, length=3.5)

out = os.path.join(WORK, 'tcf7_50kb_landscape_12clusters.png')
fig.savefig(out, dpi=400, facecolor=WHITE, bbox_inches='tight')
fig.savefig(out.replace('.png', '.pdf'), facecolor=WHITE, bbox_inches='tight')
print('Successfully saved 12 clusters landscape to', out)
