#!/usr/bin/env python3
"""
Append three-way keyword overlap analysis to keyword_analysis.ipynb.

Computes for each of the three pairs (human/original, GPT/original, human/GPT):
  1. Lexical overlap  — token containment + token Jaccard
  2. Semantic similarity — centroid cosine + greedy best-match
  3. Directional coverage @ threshold

The "original" side is the full story text.  For semantic comparisons,
the original story is embedded as a single text (for centroid) and also
split into sentences (for greedy per-sentence matching against keyword
embeddings).
"""

import json
from pathlib import Path

NOTEBOOK = Path('keyword_analysis.ipynb')

def md(source: str) -> dict:
    """Create a markdown cell."""
    return {
        'cell_type': 'markdown',
        'metadata': {},
        'source': source.splitlines(True),
    }

def code(source: str) -> dict:
    """Create a code cell."""
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': source.splitlines(True),
    }

# ── New cells ────────────────────────────────────────────────────────────────

new_cells = []

# ════════════════════════════════════════════════════════════════════════════
# SECTION 11:  Three-way keyword overlap
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## 11. Three-way keyword overlap: human / original / GPT

Sections 3–6 compared **human keywords ↔ GPT keywords** only. This section adds the **original story text** as a third reference point, computing all three pair-wise comparisons:

| Pair | Question answered |
|------|-------------------|
| **Human / Original** | Are the human-selected keywords grounded in the original story's language? |
| **GPT / Original** | Are the GPT-selected keywords grounded in the original story's language? |
| **Human / GPT** | Do human and GPT keywords agree with each other? (recap of Section 3/5) |

For lexical measures the original is its full token set. For semantic measures the original story is embedded as a whole text (centroid comparison) and also split into sentences (greedy per-sentence matching).
"""))

# ── 11a: Lexical three-way ────────────────────────────────────────────────

new_cells.append(md("""\
### 11a. Lexical three-way overlap

- **Token containment**: fraction of keyword tokens that appear anywhere in the other text's token set.
- **Token Jaccard**: intersection-over-union of token sets.

For **keyword ↔ original** pairs the original's token set is typically much larger, so containment is the more informative metric (Jaccard is deflated by the original's vocabulary size).
"""))

new_cells.append(code("""\
# ── 11a: Lexical three-way overlap ──────────────────────────────────────────

# Make sure the original story text is available
if 'text' not in d.columns:
    # re-merge from the original dataframe
    _df_raw = pd.read_excel(DATA_PATH)
    d = d.merge(
        _df_raw[['id', 'text']].rename(columns={'id': 'story_id'}).drop_duplicates('story_id'),
        on='story_id', how='left'
    )

d['orig_toks'] = d['text'].map(lambda s: set(re.findall(r'\\b\\w+\\b', str(s).lower())))

def kw_tokens(kw_list):
    \"\"\"Union of all tokens across a list of keyword phrases.\"\"\"
    return set().union(*[set(re.findall(r'\\b\\w+\\b', str(x).lower())) for x in kw_list]) if kw_list else set()

d['hum_toks'] = d['hum_kw'].map(kw_tokens)
d['gpt_toks'] = d['gpt_kw'].map(kw_tokens)

def token_containment(src_toks, ref_toks):
    \"\"\"Fraction of src tokens found in ref token set.\"\"\"
    if not src_toks:
        return 0.0
    return len(src_toks & ref_toks) / len(src_toks)

def jaccard(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 0.0

# --- Three pairs ---
d['lex_hum_orig_contain'] = d.apply(lambda r: token_containment(r['hum_toks'], r['orig_toks']), axis=1)
d['lex_gpt_orig_contain'] = d.apply(lambda r: token_containment(r['gpt_toks'], r['orig_toks']), axis=1)
d['lex_hum_gpt_contain']  = d.apply(lambda r: token_containment(r['hum_toks'], r['gpt_toks']), axis=1)

d['lex_hum_orig_jaccard']  = d.apply(lambda r: jaccard(r['hum_toks'], r['orig_toks']), axis=1)
d['lex_gpt_orig_jaccard']  = d.apply(lambda r: jaccard(r['gpt_toks'], r['orig_toks']), axis=1)
d['lex_hum_gpt_jaccard']   = d.apply(lambda r: jaccard(r['hum_toks'], r['gpt_toks']), axis=1)

# Story-level aggregation
lex_story = d.groupby('story_id')[
    ['lex_hum_orig_contain', 'lex_gpt_orig_contain', 'lex_hum_gpt_contain',
     'lex_hum_orig_jaccard', 'lex_gpt_orig_jaccard', 'lex_hum_gpt_jaccard']
].mean()

print('=== 11a: Lexical three-way overlap (story-level means) ===')
print()
print(f'{\"Pair\":22s}  {\"token containment\":>18s}  {\"token Jaccard\":>14s}')
print('-' * 58)
for lbl, cc, jc in [('human → original', 'lex_hum_orig_contain', 'lex_hum_orig_jaccard'),
                     ('GPT → original',   'lex_gpt_orig_contain', 'lex_gpt_orig_jaccard'),
                     ('human ↔ GPT',      'lex_hum_gpt_contain',  'lex_hum_gpt_jaccard')]:
    print(f'{lbl:22s}  {lex_story[cc].mean():18.3f}  {lex_story[jc].mean():14.3f}')

# Wilcoxon: human→orig vs GPT→orig containment
from scipy.stats import wilcoxon as _wilcoxon
try:
    w_stat, w_p = _wilcoxon(lex_story['lex_hum_orig_contain'], lex_story['lex_gpt_orig_contain'])
    print(f'\\nWilcoxon (human→orig vs GPT→orig containment): stat={w_stat:.3g}  p={w_p:.2e}')
except Exception as e:
    print(f'\\nWilcoxon skipped: {e}')

# Bar chart
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

pairs = ['human→orig', 'GPT→orig', 'human↔GPT']
pair_colors = [COLORS['human'], COLORS['gpt'], '#7B68EE']

# Containment
vals_c = [lex_story['lex_hum_orig_contain'].mean(),
          lex_story['lex_gpt_orig_contain'].mean(),
          lex_story['lex_hum_gpt_contain'].mean()]
axes[0].bar(pairs, vals_c, color=pair_colors)
axes[0].set_ylim(0, 1); axes[0].set_ylabel('fraction')
axes[0].set_title('Token containment (keyword tokens found in other)')

# Jaccard
vals_j = [lex_story['lex_hum_orig_jaccard'].mean(),
          lex_story['lex_gpt_orig_jaccard'].mean(),
          lex_story['lex_hum_gpt_jaccard'].mean()]
axes[1].bar(pairs, vals_j, color=pair_colors)
axes[1].set_ylim(0, 1); axes[1].set_ylabel('Jaccard')
axes[1].set_title('Token Jaccard')

plt.suptitle('Lexical three-way keyword overlap (story-level)', y=1.02)
plt.tight_layout(); plt.show()
"""))

# ── 11b: Embed original stories ──────────────────────────────────────────

new_cells.append(md("""\
### 11b. Embed original stories & split into sentences

For semantic three-way comparisons we need:
1. A **whole-text embedding** of each original story (for centroid cosine against keyword centroids).
2. **Sentence-level embeddings** of each original story (for greedy keyword-to-sentence matching).
"""))

new_cells.append(code("""\
# ── 11b: embed original stories ──────────────────────────────────────────────

import re as _re

def split_sentences(text):
    \"\"\"Simple sentence splitter on terminal punctuation.\"\"\"
    sents = _re.split(r'(?<=[.!?])\\s+', str(text).strip())
    return [s.strip() for s in sents if len(s.strip()) > 5]

# Build sentence lists per row
d['orig_sents'] = d['text'].map(split_sentences)

# Collect unique texts to embed (whole stories + individual sentences)
orig_stories = d['text'].astype(str).tolist()
all_sents = sorted({s for slist in d['orig_sents'] for s in slist})
print(f'unique original stories to embed (whole): {len(set(orig_stories))}')
print(f'unique original sentences: {len(all_sents)}')

# Embed with every model
EMB_ORIG = {}     # EMB_ORIG[model] = {'whole': (N, dim), 'sents': dict sentence->vec}
for key, cfg in MODELS.items():
    print(f'\\n=== embedding original stories with {key} ({cfg[\"name\"]}) ===')
    enc = get_encoder(cfg)

    # Whole-story embeddings (one per row)
    whole_vecs = enc(orig_stories)   # (N, dim)

    # Sentence-level embeddings
    sent_vecs = enc(all_sents)       # (n_sents, dim)
    sent_lut = dict(zip(all_sents, sent_vecs))

    EMB_ORIG[key] = {
        'whole': whole_vecs,
        'sent_lut': sent_lut,
    }

print('\\nOriginal-story embeddings done for all models.')
"""))

# ── 11c: Semantic three-way similarity ────────────────────────────────────

new_cells.append(md("""\
### 11c. Semantic three-way similarity

For each pair we compute:
- **Centroid cosine**: cosine between the mean-pooled keyword vector and the whole-story embedding (or the other keyword centroid for human↔GPT).
- **Greedy best-match**: for each keyword, find the max cosine to any sentence in the other text (or any keyword on the other side). Symmetrised for human↔GPT; directional for keyword→original.
"""))

new_cells.append(code("""\
# ── 11c: Semantic three-way similarity ────────────────────────────────────────

def centroid_cos_asym(kw_mat, ref_vec):
    \"\"\"Cosine between keyword centroid (K,dim) and a single reference vector (dim,).\"\"\"
    c = kw_mat.mean(0)
    cn = np.linalg.norm(c); rn = np.linalg.norm(ref_vec)
    if cn < 1e-12 or rn < 1e-12:
        return 0.0
    return float((c / cn) @ (ref_vec / rn))

def greedy_kw_to_sents(kw_mat, sent_mat):
    \"\"\"Mean over keywords of max cosine to any sentence.\"\"\"
    if len(kw_mat) == 0 or len(sent_mat) == 0:
        return np.nan
    S = kw_mat @ sent_mat.T    # (K, n_sents)
    return float(S.max(1).mean())

rows_3w = []
for i in range(N):
    rec = {'story_id': d['story_id'].iat[i], 'tag': d['tag'].iat[i]}

    sents_i = d['orig_sents'].iat[i]

    for key in MODELS:
        H = EMB_KW[key]['hum'][i]           # (K, dim)
        G = EMB_KW[key]['gpt'][i]           # (K, dim)
        O_whole = EMB_ORIG[key]['whole'][i]  # (dim,)

        # Build sentence matrix for this row's original story
        sent_lut = EMB_ORIG[key]['sent_lut']
        if sents_i:
            O_sents = np.vstack([sent_lut[s] for s in sents_i if s in sent_lut])
        else:
            O_sents = np.empty((0, H.shape[1]))

        # --- Centroid cosine ---
        rec[f'cent_hum_orig_{key}'] = centroid_cos_asym(H, O_whole)
        rec[f'cent_gpt_orig_{key}'] = centroid_cos_asym(G, O_whole)
        rec[f'cent_hum_gpt_{key}']  = centroid_cos(H, G)  # existing function

        # --- Greedy best-match ---
        # keyword → original sentences
        rec[f'greedy_hum_orig_{key}'] = greedy_kw_to_sents(H, O_sents) if len(O_sents) > 0 else np.nan
        rec[f'greedy_gpt_orig_{key}'] = greedy_kw_to_sents(G, O_sents) if len(O_sents) > 0 else np.nan
        # human ↔ GPT (symmetric, as in Section 5)
        rec[f'greedy_hum_gpt_{key}'] = 0.5 * (greedy_match(H, G) + greedy_match(G, H))

    rows_3w.append(rec)

sim_3w = pd.DataFrame(rows_3w)
sim_3w_story = sim_3w.groupby('story_id', as_index=False).mean(numeric_only=True)

print('=== 11c: Semantic three-way similarity (story-level means) ===')
print()
for metric, mlabel in [('cent', 'Centroid cosine'), ('greedy', 'Greedy best-match')]:
    print(f'--- {mlabel} ---')
    print(f'{\"Model\":12s}  {\"human/orig\":>11s}  {\"GPT/orig\":>9s}  {\"human/GPT\":>10s}')
    print('-' * 48)
    for key in MODELS:
        ho = sim_3w_story[f'{metric}_hum_orig_{key}'].mean()
        go = sim_3w_story[f'{metric}_gpt_orig_{key}'].mean()
        hg = sim_3w_story[f'{metric}_hum_gpt_{key}'].mean()
        print(f'{key:12s}  {ho:11.3f}  {go:9.3f}  {hg:10.3f}')
    print()
"""))

# ── 11c-plot: Grouped bar chart ───────────────────────────────────────────

new_cells.append(code("""\
# ── 11c plot: grouped bar chart of centroid cosine + greedy per pair ──────────

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
x = np.arange(len(MODELS))
w = 0.25
order = list(MODELS.keys())

for ax, (pfx, title) in zip(axes, [('cent', 'Centroid cosine'), ('greedy', 'Greedy best-match')]):
    ho = [sim_3w_story[f'{pfx}_hum_orig_{k}'].mean() for k in order]
    go = [sim_3w_story[f'{pfx}_gpt_orig_{k}'].mean() for k in order]
    hg = [sim_3w_story[f'{pfx}_hum_gpt_{k}'].mean() for k in order]

    ax.bar(x - w, ho, w, label='human / original', color=COLORS['human'])
    ax.bar(x,     go, w, label='GPT / original',   color=COLORS['gpt'])
    ax.bar(x + w, hg, w, label='human / GPT',      color='#7B68EE')

    ax.set_xticks(x); ax.set_xticklabels(order, rotation=30, ha='right')
    ax.set_ylim(0, 1); ax.set_ylabel('similarity')
    ax.set_title(title); ax.legend(fontsize=8)

plt.suptitle('Three-way keyword–story semantic similarity', y=1.02)
plt.tight_layout(); plt.show()
"""))

# ── 11c boxplots ──────────────────────────────────────────────────────────

new_cells.append(code("""\
# ── 11c boxplots: per-story distribution for a representative model ──────────

REP = 'e5-large-v2'  # representative contextual model

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, (pfx, title) in zip(axes, [('cent', 'Centroid cosine'), ('greedy', 'Greedy best-match')]):
    box_df = pd.DataFrame({
        'human/orig': sim_3w_story[f'{pfx}_hum_orig_{REP}'],
        'GPT/orig':   sim_3w_story[f'{pfx}_gpt_orig_{REP}'],
        'human/GPT':  sim_3w_story[f'{pfx}_hum_gpt_{REP}'],
    }).melt(var_name='pair', value_name='similarity')

    sns.boxplot(data=box_df, x='pair', y='similarity', ax=ax,
                palette=[COLORS['human'], COLORS['gpt'], '#7B68EE'],
                order=['human/orig', 'GPT/orig', 'human/GPT'], width=0.5)
    ax.set_ylim(0, 1); ax.set_ylabel('cosine')
    ax.set_title(f'{title} ({REP})')

plt.suptitle('Three-way keyword similarity distributions (story-level)', y=1.02)
plt.tight_layout(); plt.show()
"""))

# ── 11d: Directional coverage (three-way) ────────────────────────────────

new_cells.append(md("""\
### 11d. Three-way directional coverage

Coverage @ cosine ≥ threshold for all three pairs:
- **keyword → original**: fraction of keywords semantically matched by some sentence in the original story.
- **human ↔ GPT**: fraction of one side's keywords matched by the other (as in Section 6).

This tells us whether each source's keywords are *grounded* in the original text.
"""))

new_cells.append(code("""\
# ── 11d: three-way directional coverage @ threshold ──────────────────────────

def kw_to_sent_coverage(kw_mat, sent_mat, thr):
    \"\"\"Fraction of keywords with max cosine to any sentence >= thr.\"\"\"
    if len(kw_mat) == 0 or len(sent_mat) == 0:
        return np.nan
    S = kw_mat @ sent_mat.T
    return float((S.max(1) >= thr).mean())

cov_rows = []
for i in range(N):
    rec = {'story_id': d['story_id'].iat[i], 'tag': d['tag'].iat[i]}
    sents_i = d['orig_sents'].iat[i]

    for key in MODELS:
        H = EMB_KW[key]['hum'][i]
        G = EMB_KW[key]['gpt'][i]
        sent_lut = EMB_ORIG[key]['sent_lut']
        if sents_i:
            O_sents = np.vstack([sent_lut[s] for s in sents_i if s in sent_lut])
        else:
            O_sents = np.empty((0, H.shape[1]))

        # keywords grounded in original
        rec[f'hum_in_orig_{key}'] = kw_to_sent_coverage(H, O_sents, SEM_MATCH_THRESHOLD)
        rec[f'gpt_in_orig_{key}'] = kw_to_sent_coverage(G, O_sents, SEM_MATCH_THRESHOLD)
        # human ↔ GPT (same as Section 6)
        rec[f'gpt_covers_hum_{key}'] = coverage(H, G, SEM_MATCH_THRESHOLD)
        rec[f'hum_covers_gpt_{key}'] = coverage(G, H, SEM_MATCH_THRESHOLD)

    cov_rows.append(rec)

cov_3w = pd.DataFrame(cov_rows).groupby('story_id', as_index=False).mean(numeric_only=True)

print(f'=== 11d: Three-way coverage @ cosine >= {SEM_MATCH_THRESHOLD} (story-level) ===')
print()
print(f'{\"Model\":12s}  {\"human→orig\":>11s}  {\"GPT→orig\":>9s}  {\"Δ(h-g)\":>7s}  '\
      f'{\"GPT covers hum\":>15s}  {\"hum covers GPT\":>15s}')
print('-' * 78)
for key in MODELS:
    ho = cov_3w[f'hum_in_orig_{key}'].mean()
    go = cov_3w[f'gpt_in_orig_{key}'].mean()
    gh = cov_3w[f'gpt_covers_hum_{key}'].mean()
    hg = cov_3w[f'hum_covers_gpt_{key}'].mean()
    print(f'{key:12s}  {ho:11.3f}  {go:9.3f}  {ho-go:+7.3f}  {gh:15.3f}  {hg:15.3f}')

# Wilcoxon: human→orig vs GPT→orig for each model
print()
print('--- Wilcoxon signed-rank: human→orig vs GPT→orig grounding ---')
for key in MODELS:
    h = cov_3w[f'hum_in_orig_{key}']
    g = cov_3w[f'gpt_in_orig_{key}']
    try:
        w_stat, w_p = _wilcoxon(h, g)
        d_val = (h.mean() - g.mean()) / h.std()  # rough effect size
        print(f'[{key:12s}] human={h.mean():.3f}  GPT={g.mean():.3f}  '\
              f'Δ={h.mean()-g.mean():+.3f}  W={w_stat:.3g}  p={w_p:.2e}')
    except Exception as e:
        print(f'[{key:12s}] skipped: {e}')
"""))

# ── 11d plot: stacked/grouped bar ─────────────────────────────────────────

new_cells.append(code("""\
# ── 11d plot: three-way coverage grouped bars ────────────────────────────────

fig, ax = plt.subplots(figsize=(13, 5))
x = np.arange(len(MODELS))
w = 0.2
order = list(MODELS.keys())

ho_vals = [cov_3w[f'hum_in_orig_{k}'].mean() for k in order]
go_vals = [cov_3w[f'gpt_in_orig_{k}'].mean() for k in order]
gh_vals = [cov_3w[f'gpt_covers_hum_{k}'].mean() for k in order]
hg_vals = [cov_3w[f'hum_covers_gpt_{k}'].mean() for k in order]

ax.bar(x - 1.5*w, ho_vals, w, label='human→original', color=COLORS['human'])
ax.bar(x - 0.5*w, go_vals, w, label='GPT→original',   color=COLORS['gpt'])
ax.bar(x + 0.5*w, gh_vals, w, label='GPT covers human', color='#F4A460')
ax.bar(x + 1.5*w, hg_vals, w, label='human covers GPT', color='#7B68EE')

ax.set_xticks(x); ax.set_xticklabels(order, rotation=30, ha='right')
ax.set_ylim(0, 1); ax.set_ylabel('fraction of keywords covered')
ax.set_title(f'Three-way directional keyword coverage @ cosine ≥ {SEM_MATCH_THRESHOLD}')
ax.legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.show()
"""))

# ── 11e: Summary table + CSV export ──────────────────────────────────────

new_cells.append(md("""\
### 11e. Three-way overlap summary table

Consolidates all metrics into one table, exported to CSV.
"""))

new_cells.append(code("""\
# ── 11e: summary table ──────────────────────────────────────────────────────

summary_3w = []
for key in MODELS:
    summary_3w.append({
        'model': key, 'tier': MODELS[key]['tier'],
        # Lexical
        'lex_hum_orig_contain': lex_story['lex_hum_orig_contain'].mean(),
        'lex_gpt_orig_contain': lex_story['lex_gpt_orig_contain'].mean(),
        'lex_hum_gpt_jaccard':  lex_story['lex_hum_gpt_jaccard'].mean(),
        # Semantic centroid
        'cent_hum_orig': sim_3w_story[f'cent_hum_orig_{key}'].mean(),
        'cent_gpt_orig': sim_3w_story[f'cent_gpt_orig_{key}'].mean(),
        'cent_hum_gpt':  sim_3w_story[f'cent_hum_gpt_{key}'].mean(),
        # Semantic greedy
        'greedy_hum_orig': sim_3w_story[f'greedy_hum_orig_{key}'].mean(),
        'greedy_gpt_orig': sim_3w_story[f'greedy_gpt_orig_{key}'].mean(),
        'greedy_hum_gpt':  sim_3w_story[f'greedy_hum_gpt_{key}'].mean(),
        # Coverage
        'cov_hum_in_orig': cov_3w[f'hum_in_orig_{key}'].mean(),
        'cov_gpt_in_orig': cov_3w[f'gpt_in_orig_{key}'].mean(),
        'cov_gpt_covers_hum': cov_3w[f'gpt_covers_hum_{key}'].mean(),
        'cov_hum_covers_gpt': cov_3w[f'hum_covers_gpt_{key}'].mean(),
    })

summary_3w_df = pd.DataFrame(summary_3w).round(3)
summary_3w_df.to_csv('keyword_three_way_overlap_summary.csv', index=False)
display(summary_3w_df)
print(f'\\nSaved → keyword_three_way_overlap_summary.csv')
"""))

# ── 11f: Heatmap visualisation ───────────────────────────────────────────

new_cells.append(md("""\
### 11f. Three-way similarity heatmap

A compact 3×3 heatmap per model showing centroid cosine between each pair of sources. Diagonal is self-similarity (= 1.0).
"""))

new_cells.append(code("""\
# ── 11f: 3×3 heatmaps ───────────────────────────────────────────────────────

labels_3 = ['Original', 'Human KW', 'GPT KW']

# contextual models only for compact view
ctx_models = [k for k, v in MODELS.items() if v['tier'] == 'contextual']
fig, axes = plt.subplots(1, len(ctx_models), figsize=(4.5 * len(ctx_models), 4), squeeze=False)
axes = axes[0]

for ax, key in zip(axes, ctx_models):
    ho = sim_3w_story[f'cent_hum_orig_{key}'].mean()
    go = sim_3w_story[f'cent_gpt_orig_{key}'].mean()
    hg = sim_3w_story[f'cent_hum_gpt_{key}'].mean()

    mat = np.array([
        [1.0,  ho,  go],
        [ho,   1.0, hg],
        [go,   hg,  1.0],
    ])

    sns.heatmap(mat, annot=True, fmt='.3f', cmap='YlOrRd', vmin=0, vmax=1,
                xticklabels=labels_3, yticklabels=labels_3, ax=ax,
                cbar_kws={'shrink': 0.8})
    ax.set_title(key, fontsize=11)

plt.suptitle('Three-way centroid cosine similarity (story-level mean)', y=1.02)
plt.tight_layout(); plt.show()
"""))

# ════════════════════════════════════════════════════════════════════════════
# Apply changes
# ════════════════════════════════════════════════════════════════════════════

with open(NOTEBOOK, 'r', encoding='utf-8') as f:
    nb = json.load(f)

nb['cells'].extend(new_cells)

with open(NOTEBOOK, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f'✓ Appended {len(new_cells)} cells to {NOTEBOOK}')
print(f'  Total cells now: {len(nb["cells"])}')
