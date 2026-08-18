#!/usr/bin/env python3
"""
Append missing analyses from multi_embedding_analysis_v3.ipynb
into response_multi_embedding_analysis.ipynb.

Adapts all retell-specific references to the response context:
  - human_retell → human_response, gpt_retell → gpt_response
  - story_fid → story_fidelity
  - cos_h_{key} → human_fidelity_{model_key}
  - cos_g_{key} → gpt_fidelity_{model_key}
  - story_centroids returns 5 values (sids, tags, O, H, G)
  - hum_wc → human_wc (already in data)
  - _unit() → unit()  (already defined in response notebook)
"""

import json
from pathlib import Path

NOTEBOOK = Path('response_multi_embedding_analysis.ipynb')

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

# ── New cells to append ─────────────────────────────────────────────────────

new_cells = []

# ════════════════════════════════════════════════════════════════════════════
# SECTION 5: Sentence-level coverage vs addition
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## 5. Sentence-level coverage vs. addition

Coverage = fraction of original-story sentences echoed by the response; addition = fraction of response sentences not grounded in the original. Run only for sentence-transformer models.
"""))

new_cells.append(code("""\
RUN_SENTENCE_LEVEL = False    # set True to run (heavy computation)
SENTENCE_MODELS = ['bge-m3']
SENT_MATCH_THRESHOLD = 0.55

if RUN_SENTENCE_LEVEL:
    sent_models = [k for k in SENTENCE_MODELS if MODELS[k]['backend'] == 'st']
    def split_sents(t):
        return [x.strip() for x in re.split(r'(?<=[.!?])\\s+', str(t).strip()) if x.strip()]
    data['_orig_s'] = data['original_story'].map(split_sents)
    data['_hum_s']  = data['human_response'].map(split_sents)
    data['_gpt_s']  = data['gpt_response'].map(split_sents)
    all_sents = sorted({s for col in ['_orig_s', '_hum_s', '_gpt_s'] for lst in data[col] for s in lst})
    print(f'unique sentences: {len(all_sents)}  | models: {sent_models}')

    def cov_add(rs, os_, lut, thr):
        if not rs or not os_:
            return np.nan, np.nan
        R = np.vstack([lut[s] for s in rs]); O = np.vstack([lut[s] for s in os_])
        S = R @ O.T
        return (S.max(0) >= thr).mean(), (S.max(1) < thr).mean()

    rec = []
    for key in sent_models:
        cfg = MODELS[key]; m = load_model(cfg)
        v = m.encode([cfg['prefix'] + s for s in all_sents], normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=True, batch_size=64)
        lut = dict(zip(all_sents, v)); del m
        for _, r in data.iterrows():
            ch, ah = cov_add(r['_hum_s'], r['_orig_s'], lut, SENT_MATCH_THRESHOLD)
            cg, ag = cov_add(r['_gpt_s'], r['_orig_s'], lut, SENT_MATCH_THRESHOLD)
            rec.append({'story_id': r['story_id'], 'model': key, 'cov_h': ch, 'add_h': ah, 'cov_g': cg, 'add_g': ag})
    sent_df = pd.DataFrame(rec).groupby(['story_id', 'model'], as_index=False).mean()

    fig, axes = plt.subplots(len(sent_models), 2, figsize=(11, 4 * len(sent_models)), squeeze=False)
    print('\\n=== Analysis 5: sentence-level coverage & addition ===')
    for i, key in enumerate(sent_models):
        s = sent_df[sent_df.model == key]
        for j, (hc, gc, lbl) in enumerate([('cov_h', 'cov_g', 'coverage of original'),
                                           ('add_h', 'add_g', 'added (ungrounded) content')]):
            wilcoxon_stat, wilcoxon_p = wilcoxon(s[hc], s[gc])
            t_stat, t_p = ttest_rel(s[hc], s[gc])
            d = cohens_d_paired(s[hc], s[gc])
            print(f'[{key}] {lbl}: human={s[hc].mean():.2f} gpt={s[gc].mean():.2f} d(h-g)={d:+.2f} '
                  f'wilcoxon_stat={wilcoxon_stat:.3g} wilcoxon_p={wilcoxon_p:.1e} '
                  f't_stat={t_stat:.3g} t_p={t_p:.1e}')
            long = pd.DataFrame({'val': pd.concat([s[hc], s[gc]], ignore_index=True),
                                 'source': ['human'] * len(s) + ['gpt'] * len(s)})
            sns.barplot(data=long, x='source', y='val', ax=axes[i][j], errorbar='se',
                        palette=[COLORS['human'], COLORS['gpt']])
            axes[i][j].set_title(f'{key}: {lbl}'); axes[i][j].set_ylabel('fraction'); axes[i][j].set_xlabel('')
    plt.tight_layout(); plt.show()
else:
    print('RUN_SENTENCE_LEVEL = False -> skipped (set True to run analysis 5)')
"""))

# ════════════════════════════════════════════════════════════════════════════
# SECTION 5b: Drift histograms (enhance existing Section 2)
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## 5b. Drift direction angle histograms

Histogram of the angle between original→human and original→GPT drift vectors for each model (0° = same direction, 90° = unrelated).
"""))

new_cells.append(code("""\
def grid(n, ncols=4, w=3.4, h=3.6):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    axl = [axes[i // ncols][i % ncols] for i in range(nrows * ncols)]
    return fig, axl

print('=== Analysis 5b: drift magnitude & direction histograms ===')
fig, axl = grid(len(MODELS))
for ax, model_key in zip(axl, MODELS):
    story_ids, tags, O, H, G = story_centroids(model_key)
    dh, dg = H - O, G - O
    mh, mg = np.linalg.norm(dh, axis=1), np.linalg.norm(dg, axis=1)
    cosang = np.sum(dh * dg, axis=1) / (np.linalg.norm(dh, axis=1) * np.linalg.norm(dg, axis=1) + 1e-12)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    wilcoxon_stat, wilcoxon_p = wilcoxon(mh, mg)
    t_stat, t_p = ttest_rel(mh, mg)
    d = cohens_d_paired(mh, mg)
    print(f'[{model_key:12s}] drift human={mh.mean():.3f} gpt={mg.mean():.3f} d(h-g)={d:+.2f} '
          f'wilcoxon_stat={wilcoxon_stat:.3g} wilcoxon_p={wilcoxon_p:.1e} '
          f't_stat={t_stat:.3g} t_p={t_p:.1e} | median angle={np.median(ang):.0f} deg')
    sns.histplot(ang, bins=18, ax=ax, color=COLORS['original'])
    ax.axvline(90, color='red', ls='--', lw=1); ax.set_title(model_key, fontsize=10); ax.set_xlabel('deg')
for k in range(len(MODELS), len(axl)):
    axl[k].axis('off')
plt.suptitle('Drift direction angles: original→human vs original→GPT', y=1.01)
plt.tight_layout(); plt.show()
"""))

# ════════════════════════════════════════════════════════════════════════════
# SECTION 6: Within-story homogeneity
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## 6. Within-story homogeneity

Mean pairwise cosine among a story's human responses vs. its GPT responses. Higher = more uniform ("house style"). Only stories with >= 2 responses contribute.
"""))

new_cells.append(code("""\
def within_story_dispersion(model_key):
    recs = []
    for sid, idx in data.groupby('story_id').groups.items():
        idx = list(idx)
        if len(idx) < 2:
            continue
        H, G = EMB[model_key]['human'][idx], EMB[model_key]['gpt'][idx]
        def mpc(M):
            S = M @ M.T; iu = np.triu_indices(len(M), 1); return S[iu].mean()
        recs.append({'story_id': sid, 'human': mpc(H), 'gpt': mpc(G)})
    return pd.DataFrame(recs)

print('=== Analysis 6: within-story homogeneity (higher = more uniform) ===')
fig, axl = grid(len(MODELS))
for ax, model_key in zip(axl, MODELS):
    disp = within_story_dispersion(model_key)
    if len(disp) == 0:
        ax.set_title(f'{model_key}\\n(no multi-response stories)', fontsize=9); continue
    wilcoxon_stat, wilcoxon_p = wilcoxon(disp['human'], disp['gpt'])
    t_stat, t_p = ttest_rel(disp['human'], disp['gpt'])
    d = cohens_d_paired(disp['human'], disp['gpt'])
    print(f'[{model_key:12s}] human={disp.human.mean():.3f} gpt={disp.gpt.mean():.3f} d(h-g)={d:+.2f} '
          f'wilcoxon_stat={wilcoxon_stat:.3g} wilcoxon_p={wilcoxon_p:.1e} '
          f't_stat={t_stat:.3g} t_p={t_p:.1e}, n={len(disp)}')
    long = disp.melt('story_id', var_name='source', value_name='cos')
    sns.boxplot(data=long, x='source', y='cos', ax=ax, width=.5, order=['human', 'gpt'],
                palette=[COLORS['human'], COLORS['gpt']])
    ax.set_title(model_key, fontsize=10); ax.set_xlabel(''); ax.set_ylabel('mean pairwise cos')
for k in range(len(MODELS), len(axl)):
    axl[k].axis('off')
plt.suptitle('Within-story response homogeneity', y=1.01)
plt.tight_layout(); plt.show()
"""))

# ════════════════════════════════════════════════════════════════════════════
# SECTION 7: Human-vs-GPT distinguishability (dedicated bar chart)
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## 7. Human-vs-GPT distinguishability

Logistic regression separating human from GPT responses, GroupKFold by story. Accuracy = how distinct GPT's signature is (50% = indistinguishable).
"""))

new_cells.append(code("""\
print('=== Analysis 7: human-vs-GPT distinguishability ===')
accs = {}
for model_key in MODELS:
    X = np.vstack([EMB[model_key]['human'], EMB[model_key]['gpt']])
    y = np.r_[np.zeros(len(data)), np.ones(len(data))]
    groups = np.r_[data.story_id.values, data.story_id.values]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))
    sc = cross_val_score(clf, X, y, groups=groups, cv=GroupKFold(5), scoring='accuracy')
    accs[model_key] = (sc.mean(), sc.std())
    print(f'[{model_key:12s}] accuracy = {sc.mean():.1%} +/- {sc.std():.1%}')

fig, ax = plt.subplots(figsize=(8, 4))
ks = list(accs)
ax.bar(ks, [accs[k][0] for k in ks], yerr=[accs[k][1] for k in ks],
       color=[TIER_COLORS[MODELS[k]['tier']] for k in ks], capsize=4)
ax.axhline(0.5, color='gray', ls='--', lw=1, label='chance')
ax.set_ylim(0, 1); ax.set_ylabel('accuracy'); ax.set_title('Human vs GPT response distinguishability')
plt.setp(ax.get_xticklabels(), rotation=30, ha='right'); ax.legend()
plt.tight_layout(); plt.show()
"""))

# ════════════════════════════════════════════════════════════════════════════
# SECTION 8: Story identifiability (retrieval)
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## 8. Story identifiability

For each story's human/GPT response centroid, does the nearest original = its own story? Top-1 accuracy + MRR vs. chance.
"""))

new_cells.append(code("""\
print('=== Analysis 8: does a response retrieve its own original? ===')
fig, axl = grid(len(MODELS))
for ax, model_key in zip(axl, MODELS):
    story_ids, tags, O, H, G = story_centroids(model_key)
    def retr(R, O):
        S = R @ O.T; correct = np.diag(S); ranks = (S > correct[:, None]).sum(1)
        return (ranks == 0).mean(), (1.0 / (ranks + 1)).mean()
    th, mh = retr(H, O); tg, mg = retr(G, O); chance = 1.0 / len(O)
    print(f'[{model_key:12s}] top1 human={th:.1%} gpt={tg:.1%} | MRR h={mh:.3f} g={mg:.3f} (chance {chance:.1%})')
    ax.bar(['human', 'gpt'], [th, tg], color=[COLORS['human'], COLORS['gpt']])
    ax.axhline(chance, color='gray', ls='--', lw=1)
    ax.set_ylim(0, 1); ax.set_title(model_key, fontsize=10); ax.set_ylabel('top-1')
for k in range(len(MODELS), len(axl)):
    axl[k].axis('off')
plt.suptitle('Response → original story retrieval (top-1 accuracy)', y=1.01)
plt.tight_layout(); plt.show()
"""))

# ════════════════════════════════════════════════════════════════════════════
# SECTION 9: 2D PCA maps
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## 9. 2D map of the embedding space

PCA of per-story centroids, colored by source, with faint original→response lines. Look for whether GPT clusters tighter and whether the two response types sit on the same side of the originals.
"""))

new_cells.append(code("""\
print('=== Analysis 9: 2D PCA maps ===')
fig, axl = grid(len(MODELS), ncols=4, w=4.0, h=4.0)
for ax, model_key in zip(axl, MODELS):
    story_ids, tags, O, H, G = story_centroids(model_key)
    Z = np.vstack([O, H, G]); n = len(O)
    pca2 = PCA(n_components=2).fit(Z)
    P = pca2.transform(Z)
    var2 = pca2.explained_variance_ratio_[:2].sum()

    for i in range(min(n, 40)):
        ax.plot([P[i, 0], P[n+i, 0]], [P[i, 1], P[n+i, 1]], color=COLORS['human'], lw=.3, alpha=.3)
        ax.plot([P[i, 0], P[2*n+i, 0]], [P[i, 1], P[2*n+i, 1]], color=COLORS['gpt'], lw=.3, alpha=.3)
    for grp, sl in [('original', P[:n]), ('human', P[n:2*n]), ('gpt', P[2*n:])]:
        ax.scatter(sl[:, 0], sl[:, 1], s=10, alpha=.55, label=grp, color=COLORS[grp])
    ax.set_title(f'{model_key}\\n(PC1+2={var2:.0%})', fontsize=9)
    ax.legend(fontsize=7, markerscale=1.5)

for k in range(len(MODELS), len(axl)):
    axl[k].axis('off')
plt.suptitle('PCA of per-story centroids (original / human response / GPT response)', y=1.02)
plt.tight_layout(); plt.show()
"""))

# ════════════════════════════════════════════════════════════════════════════
# SECTION 10: PCA diagnostics (9a–9f from source)
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## 10. Quantifying the 2D map

The PCA scatter is *hypothesis-generating*. Before writing any claim down, these diagnostics are needed:

1. **Variance explained** — how much of the real structure does the 2D view show?
2. **Separability in full dimensions** — silhouette score + 3-class grouped-CV accuracy
3. **Human intermediate test** — does the human centroid sit between original and GPT on the original→GPT axis?
4. **Axis characterisation** — does PC1 encode length or source?
5. **Scree plot** — how many dimensions carry real structure?
6. **LDA projection** — supervised 2D view that maximises source separation
"""))

new_cells.append(code("""\
# 10a) Variance explained by PC1+PC2 for every model
print('=== Analysis 10a: variance explained by the 2D view ===')
print(f'{\"Model\":15s}  {\"PC1\":>6s}  {\"PC2\":>6s}  {\"PC1+2\":>7s}  {\"PC1+PC2+PC3+PC4\":>16s}')
print('-' * 55)

var_rows = []
for model_key in MODELS:
    story_ids, tags, O, H, G = story_centroids(model_key)
    Z = np.vstack([O, H, G])
    n_comp = min(10, Z.shape[0] - 1, Z.shape[1])
    ev = PCA(n_components=n_comp).fit(Z).explained_variance_ratio_
    row = {'model': model_key, 'PC1': ev[0], 'PC2': ev[1],
           'PC1+2': ev[:2].sum(), 'PC1..4': ev[:4].sum() if len(ev) >= 4 else ev.sum()}
    var_rows.append(row)
    print(f'{model_key:15s}  {ev[0]:.3f}  {ev[1]:.3f}  {ev[:2].sum():.3f}    {ev[:4].sum():.3f}')
"""))

new_cells.append(code("""\
# 10b) Separability in full embedding dimensions
# Silhouette score (cosine) + 3-class (original / human / gpt) grouped-CV accuracy
from sklearn.metrics import silhouette_score

print('=== Analysis 10b: source separability in full dimensions ===')
print(f'{\"Model\":15s}  {\"silhouette\":>11s}  {\"3-class acc\":>12s}  {\"chance\":>7s}')
print('-' * 55)

sep_rows = []
for model_key in MODELS:
    story_ids, tags, O, H, G = story_centroids(model_key)
    Z = np.vstack([O, H, G]); n = len(O)
    labels = np.array(['original'] * n + ['human'] * n + ['gpt'] * n)
    sil = silhouette_score(Z, labels, metric='cosine')

    y3 = np.array([0]*n + [1]*n + [2]*n)
    g3 = np.tile(np.arange(n), 3)
    clf3 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))
    sc3 = cross_val_score(clf3, Z, y3, groups=g3, cv=GroupKFold(5), scoring='accuracy')
    chance = 1.0 / 3

    sep_rows.append({'model': model_key, 'silhouette_cosine': sil,
                     '3class_acc': sc3.mean(), 'chance': chance})
    print(f'{model_key:15s}  {sil:+.3f}        {sc3.mean():.3f}        {chance:.3f}')
"""))

new_cells.append(code("""\
# 10c) "Human intermediate" projection test
# Project all story points onto the original -> GPT axis.
# If the human mean lands strictly between original (approx 0) and GPT (approx 1 normalised),
# "intermediate" holds.

from scipy.stats import mannwhitneyu

print('=== Analysis 10c: is human intermediate on the original→GPT axis? ===')
print(f'{\"Model\":15s}  {\"orig_proj\":>9s}  {\"hum_proj\":>9s}  {\"gpt_proj\":>9s}  {\"intermediate?\":>13s}  {\"p\":>8s}')
print('-' * 75)

proj_rows = []
for model_key in MODELS:
    story_ids, tags, O, H, G = story_centroids(model_key)
    oc, gc = O.mean(0), G.mean(0)
    ax_ = gc - oc; ax_len = np.linalg.norm(ax_)
    if ax_len < 1e-12:
        continue
    ax_n = ax_ / ax_len
    proj_fn = lambda M: ((M - oc) @ ax_n) / ax_len
    po, ph, pg = proj_fn(O), proj_fn(H), proj_fn(G)
    between = (ph.mean() > po.mean()) and (ph.mean() < pg.mean())
    _, p = mannwhitneyu(ph, pg, alternative='two-sided')
    proj_rows.append({'model': model_key, 'orig_mean': po.mean(), 'hum_mean': ph.mean(),
                      'gpt_mean': pg.mean(), 'intermediate': between, 'p': p})
    print(f'{model_key:15s}  {po.mean():+.3f}     {ph.mean():+.3f}     {pg.mean():+.3f}     '
          f'{\"YES\" if between else \"NO\":>13s}  {p:.4f}')
"""))

new_cells.append(code("""\
# 10d) Axis characterisation — what does PC1 encode?
# Correlate per-text PC scores with text length and source identity.
# A strong length correlation means the "separation" may be a length artefact.

print('=== Analysis 10d: what does PC1 encode? (length confound check) ===')
print(f'{\"Model\":15s}  {\"PC1~length r\":>13s}  {\"PC2~length r\":>13s}  {\"PC1~source r\":>13s}')
print('-' * 60)

char_rows = []
for model_key in MODELS:
    story_ids, tags, O, H, G = story_centroids(model_key)
    Z = np.vstack([O, H, G]); n = len(O)
    pca2 = PCA(n_components=2).fit(Z)
    P = pca2.transform(Z)

    # Story-level word counts
    story_wcs_local = data.groupby('story_id')[['human_wc', 'gpt_wc']].mean()
    orig_wcs = data.groupby('story_id').apply(
        lambda g: len(re.findall(r'\\b\\w+\\b', str(g['original_story'].iloc[0]).lower())))

    wc_list = []
    for sid in story_ids:
        owc = orig_wcs.get(sid, 0)
        hwc = story_wcs_local.loc[sid, 'human_wc'] if sid in story_wcs_local.index else 0
        gwc = story_wcs_local.loc[sid, 'gpt_wc'] if sid in story_wcs_local.index else 0
        wc_list.extend([owc, hwc, gwc])
    wc_arr = np.array(wc_list)

    src_arr = np.array([0]*n + [1]*n + [2]*n)

    r_len1, _ = spearmanr(P[:, 0], wc_arr)
    r_len2, _ = spearmanr(P[:, 1], wc_arr)
    r_src1, _ = spearmanr(P[:, 0], src_arr)

    char_rows.append({'model': model_key, 'PC1_vs_length': r_len1,
                      'PC2_vs_length': r_len2, 'PC1_vs_source': r_src1})
    print(f'{model_key:15s}  {r_len1:+.3f}          {r_len2:+.3f}          {r_src1:+.3f}')

print()
print('Note: |r| > 0.5 for PC1~length means the source separation likely reflects')
print('      text-length differences. Rerun PCA on length-matched subsets to check.')
"""))

new_cells.append(code("""\
# 10e) Scree plot — how many dimensions carry real structure?
# If the curve drops sharply after PC2, the 2D view is most of the story.
# If it decays slowly, any 2D plot is showing only a thin slice.

print('=== Analysis 10e: scree plots ===')
fig, axl = grid(len(MODELS), ncols=4, w=3.4, h=3.0)
for ax, model_key in zip(axl, MODELS):
    story_ids, tags, O, H, G = story_centroids(model_key)
    Z = np.vstack([O, H, G])
    n_comp = min(20, Z.shape[0] - 1, Z.shape[1])
    ev = PCA(n_components=n_comp).fit(Z).explained_variance_ratio_
    ax.bar(range(1, len(ev) + 1), ev, color=TIER_COLORS[MODELS[model_key]['tier']])
    ax.set_title(model_key, fontsize=9)
    ax.set_xlabel('PC'); ax.set_ylabel('var explained')
    ax.set_xlim(0.5, min(20, len(ev)) + 0.5)
for k in range(len(MODELS), len(axl)):
    axl[k].axis('off')
plt.suptitle('Scree plots — variance explained per principal component', y=1.01)
plt.tight_layout(); plt.show()
"""))

new_cells.append(code("""\
# 10f) LDA projection — supervised 2D view that *maximises* source separation
# Unlike PCA, LDA finds the axes that best separate original / human / gpt.

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

print('=== Analysis 10f: LDA projections ===')
fig, axl = grid(len(MODELS), ncols=4, w=4.0, h=4.0)
for ax, model_key in zip(axl, MODELS):
    story_ids, tags, O, H, G = story_centroids(model_key)
    Z = np.vstack([O, H, G]); n = len(O)
    labels = np.array(['original'] * n + ['human'] * n + ['gpt'] * n)

    lda = LinearDiscriminantAnalysis(n_components=2)
    L = lda.fit_transform(Z, labels)

    for grp, sl in [('original', L[:n]), ('human', L[n:2*n]), ('gpt', L[2*n:])]:
        ax.scatter(sl[:, 0], sl[:, 1], s=10, alpha=.55, label=grp, color=COLORS[grp])
    ax.set_title(model_key, fontsize=9)
    ax.legend(fontsize=7, markerscale=1.5)
    ax.set_xlabel('LD1'); ax.set_ylabel('LD2')

for k in range(len(MODELS), len(axl)):
    axl[k].axis('off')
plt.suptitle('LDA projections — axes that maximally separate original / human / GPT', y=1.01)
plt.tight_layout(); plt.show()
"""))

# ════════════════════════════════════════════════════════════════════════════
# SECTION 11: Length-controlled PCA
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## 11. Length-controlled PCA

10d showed that PC1 may correlate with text length. Two controls:

**A. Length-matched subsets.** Bin stories by response-length quartile. Within each quartile the sources have similar lengths. Re-run PCA and the projection test; if separation and "human intermediate" survive within quartiles, the effect is real beyond length.

**B. Length-residualised embeddings.** Regress log(word-count) out of every embedding dimension (OLS, one pooled fit across sources), then re-run PCA and the projection test on the residuals.
"""))

new_cells.append(code("""\
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score as _sil

if 'orig_wc' not in data.columns:
    data['orig_wc'] = data['original_story'].map(word_count)

# story-level word counts (mean across readers)
story_wcs = data.groupby('story_id')[['orig_wc', 'human_wc', 'gpt_wc']].mean()


def _proj_stats(O, H, G):
    \"\"\"Return (silhouette, human_proj_fraction, is_intermediate) on L2-normalized vectors.\"\"\"
    from sklearn.preprocessing import normalize as _norm
    n = len(O)
    Z = np.vstack([O, H, G])
    Z_n = _norm(Z)
    labels = np.array(['original'] * n + ['human'] * n + ['gpt'] * n)
    try:
        sil = _sil(Z_n, labels, metric='cosine')
    except Exception:
        sil = float('nan')

    oc, gc = O.mean(0), G.mean(0)
    ax_ = gc - oc
    ax_len = np.linalg.norm(ax_)
    if ax_len < 1e-12:
        return sil, float('nan'), False

    ax_n = ax_ / ax_len
    proj = lambda M: ((M - oc) @ ax_n) / ax_len
    frac = proj(H).mean()
    between = (frac > proj(O).mean()) and (frac < proj(G).mean())
    return sil, frac, between


def _pca_var(O, H, G):
    Z = np.vstack([O, H, G])
    ev = PCA(n_components=min(10, Z.shape[0] - 1, Z.shape[1])).fit(Z).explained_variance_ratio_
    return ev[:2].sum()


def residualize_pooled(blocks, wc_blocks):
    \"\"\"Regress log(wc) out using ONE pooled fit, then split back into blocks.\"\"\"
    M = np.vstack(blocks)
    w = np.log1p(np.concatenate(wc_blocks)).reshape(-1, 1)
    reg = LinearRegression().fit(w, M)
    R = M - reg.predict(w)
    out, s = [], 0
    for b in blocks:
        out.append(R[s:s + len(b)])
        s += len(b)
    return out


# ── Control A: quartile-binned response-length matching ──────────────────────
print('=== Analysis 11A: length-matched subsets (response-wc quartile bins) ===')
print(f'{\"Model\":15s}  {\"quartile\":>8s}  {\"n_stories\":>9s}  {\"PC1+2%\":>7s}  '
      f'{\"silhouette\":>10s}  {\"hum_proj\":>9s}  {\"intermediate?\":>13s}')
print('-' * 80)

ctrl_a_rows = []
for model_key in MODELS:
    story_ids, _tags, O_all, H_all, G_all = story_centroids(model_key)

    mean_response_wc = np.array([
        ((story_wcs.loc[s, 'human_wc'] + story_wcs.loc[s, 'gpt_wc']) / 2.0) if s in story_wcs.index else np.nan
        for s in story_ids
    ])
    valid = ~np.isnan(mean_response_wc)
    wc_vals = mean_response_wc[valid]
    idx_v = np.where(valid)[0]

    quartiles = pd.qcut(wc_vals, 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        mask = quartiles == q
        if mask.sum() < 10:
            continue
        ii = idx_v[mask]
        O_q, H_q, G_q = O_all[ii], H_all[ii], G_all[ii]
        var2 = _pca_var(O_q, H_q, G_q)
        sil, frac, between = _proj_stats(O_q, H_q, G_q)
        print(f'{model_key:15s}  {q:>8s}  {len(ii):>9d}  {var2:.3f}    {sil:+.3f}      {frac:+.3f}     '
              f'{\"YES\" if between else \"NO\":>13s}')
        ctrl_a_rows.append({'model': model_key, 'quartile': q, 'n': len(ii),
                            'var_pc12': var2, 'silhouette': sil,
                            'hum_proj': frac, 'intermediate': between})

# ── Control B: pooled length-residualised embeddings ─────────────────────────
print()
print('=== Analysis 11B (pooled): length-residualised embeddings ===')
print(f'{\"Model\":15s}  {\"PC1+2% (raw)\":>13s}  {\"PC1+2% (resid)\":>15s}  '
      f'{\"sil (raw)\":>10s}  {\"sil (resid)\":>11s}  '
      f'{\"hum_proj (raw)\":>14s}  {\"hum_proj (resid)\":>16s}  {\"intermediate?\":>13s}')
print('-' * 115)

ctrl_b_rows = []
resid_centroids = {}
for model_key in MODELS:
    story_ids, _tags, O_all, H_all, G_all = story_centroids(model_key)

    wc_o = np.array([story_wcs.loc[s, 'orig_wc'] if s in story_wcs.index else np.nan for s in story_ids])
    wc_h = np.array([story_wcs.loc[s, 'human_wc'] if s in story_wcs.index else np.nan for s in story_ids])
    wc_g = np.array([story_wcs.loc[s, 'gpt_wc'] if s in story_wcs.index else np.nan for s in story_ids])

    valid = ~(np.isnan(wc_o) | np.isnan(wc_h) | np.isnan(wc_g))
    O_v, H_v, G_v = O_all[valid], H_all[valid], G_all[valid]
    wc_o_v, wc_h_v, wc_g_v = wc_o[valid], wc_h[valid], wc_g[valid]

    O_r, H_r, G_r = residualize_pooled([O_v, H_v, G_v], [wc_o_v, wc_h_v, wc_g_v])
    resid_centroids[model_key] = (O_r, H_r, G_r)

    var_raw = _pca_var(O_v, H_v, G_v)
    var_resid = _pca_var(O_r, H_r, G_r)
    sil_raw, frac_raw, _ = _proj_stats(O_v, H_v, G_v)
    sil_resid, frac_resid, bet_resid = _proj_stats(O_r, H_r, G_r)

    print(f'{model_key:15s}  {var_raw:.3f}          {var_resid:.3f}            '
          f'{sil_raw:+.3f}       {sil_resid:+.3f}         '
          f'{frac_raw:+.3f}          {frac_resid:+.3f}             '
          f'{\"YES\" if bet_resid else \"NO\":>13s}')
    ctrl_b_rows.append({'model': model_key, 'var_raw': var_raw, 'var_resid': var_resid,
                        'sil_raw': sil_raw, 'sil_resid': sil_resid,
                        'hum_proj_raw': frac_raw, 'hum_proj_resid': frac_resid,
                        'intermediate_resid': bet_resid})

# ── PCA scatter: pooled-residualised centroids ───────────────────────────────
print()
print('=== Analysis 11B: PCA scatter after pooled residualisation ===')
fig, axl = grid(len(MODELS), ncols=4, w=4.0, h=4.0)
for ax, model_key in zip(axl, MODELS):
    O_r, H_r, G_r = resid_centroids[model_key]
    n = len(O_r)
    Z_r = np.vstack([O_r, H_r, G_r])
    pca2 = PCA(n_components=2).fit(Z_r)
    Pr = pca2.transform(Z_r)
    var2 = pca2.explained_variance_ratio_[:2].sum()

    for i in range(min(n, 40)):
        ax.plot([Pr[i, 0], Pr[n+i, 0]], [Pr[i, 1], Pr[n+i, 1]], color=COLORS['human'], lw=.3, alpha=.3)
        ax.plot([Pr[i, 0], Pr[2*n+i, 0]], [Pr[i, 1], Pr[2*n+i, 1]], color=COLORS['gpt'], lw=.3, alpha=.3)
    for grp, sl in [('original', Pr[:n]), ('human', Pr[n:2*n]), ('gpt', Pr[2*n:])]:
        ax.scatter(sl[:, 0], sl[:, 1], s=10, alpha=.55, label=grp, color=COLORS[grp])

    ax.set_title(f'{model_key}\\n(PC1+2={var2:.0%})', fontsize=9)
    ax.legend(fontsize=7, markerscale=1.5)

for k in range(len(MODELS), len(axl)):
    axl[k].axis('off')
plt.suptitle('PCA after pooled log(word-count) residualisation\\n'
             '(single global fit; preserves between-source structure not explained by length)', y=1.02)
plt.tight_layout()
plt.show()
"""))

# ════════════════════════════════════════════════════════════════════════════
# SECTION 12: Length-controlled fidelity & homogeneity
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## 12. Length-controlled fidelity & homogeneity

After fixing residualisation to a **pooled** regression (single fit across sources), length control can be interpreted correctly.

**12A — Partial Spearman correlation for fidelity.** For each model and each story, human fidelity is paired with human response log(wc), and GPT fidelity with GPT response log(wc). We partial out log(response_wc) by residualising both fidelity and source indicator on it, then report the residual correlation.

**12B — Response-length-matched bins.** Bin stories into quartiles of **mean response wc**. Within each quartile, run Wilcoxon(human_fidelity, gpt_fidelity) and Cohen's d.

**12C — Within-story homogeneity on pooled-residualised embeddings.** Recompute Analysis 6 after regressing log(response_wc) out of embeddings using one pooled fit across human+GPT responses.
"""))

new_cells.append(code("""\
# 12A & 12B — Length-controlled fidelity (Analysis 1 with length removed)
# Matching on response length, not original length.

from scipy.stats import spearmanr as _srho

def _residualise_1d(y, x):
    \"\"\"Return residuals of regressing y on log1p(x).\"\"\"
    lx = np.log1p(np.asarray(x, float)).reshape(-1, 1)
    return y - LinearRegression().fit(lx, y).predict(lx)

# build a story-level frame with fidelity + response wcs for both sources
fid_base = story_fidelity.copy()
fid_base = fid_base.set_index('story_id')
sw = story_wcs.copy()
fid_ext = fid_base.join(sw, how='inner')

print('=== Analysis 12A: partial Spearman (fidelity | response log-wc) ===')
print(f'{\"Model\":15s}  {\"raw d (h-g)\":>11s}  {\"partial-r raw\":>13s}  {\"partial-r resid\":>15s}  {\"p (resid)\":>10s}')
print('-' * 72)

partial_rows = []
for model_key in MODELS:
    cos_h = fid_ext[f'human_fidelity_{model_key}'].values
    cos_g = fid_ext[f'gpt_fidelity_{model_key}'].values
    wc_h  = fid_ext['human_wc'].values
    wc_g  = fid_ext['gpt_wc'].values

    raw_d = cohens_d_paired(cos_h, cos_g)

    # Build stacked arrays: [human rows, gpt rows]
    fid_stacked = np.r_[cos_h, cos_g]
    src_stacked = np.r_[np.zeros(len(cos_h)), np.ones(len(cos_g))]
    wc_stacked  = np.r_[wc_h, wc_g]

    # Raw partial-r via residuals of both on log(wc)
    res_fid = _residualise_1d(fid_stacked, wc_stacked)
    res_src = _residualise_1d(src_stacked, wc_stacked)
    r_raw, _  = _srho(res_fid, res_src)

    # Partial-r after also residualising fidelity within source
    res_fid_h = _residualise_1d(cos_h, wc_h)
    res_fid_g = _residualise_1d(cos_g, wc_g)
    res_fid2  = np.r_[res_fid_h, res_fid_g]
    res_src2  = _residualise_1d(src_stacked, wc_stacked)
    r_resid, p_resid = _srho(res_fid2, res_src2)

    print(f'{model_key:15s}  {raw_d:+.3f}        {r_raw:+.3f}           {r_resid:+.3f}             {p_resid:.2e}')
    partial_rows.append({'model': model_key, 'raw_cohens_d': raw_d,
                         'partial_r_raw': r_raw, 'partial_r_resid': r_resid,
                         'partial_p': p_resid})

# ── 12B: response-length-matched bins ────────────────────────────────────────
print()
print('=== Analysis 12B: within response-length-matched bins (quartile on mean response wc) ===')
print(f'{\"Model\":15s}  {\"bin\":>5s}  {\"n\":>4s}  {\"h_mean\":>7s}  {\"g_mean\":>7s}  {\"d(h-g)\":>7s}  '
      f'{\"w_stat\":>8s}  {\"w_p\":>8s}  {\"t_stat\":>8s}  {\"t_p\":>8s}  {\"gap dir\":>9s}')
print('-' * 118)

bin_rows = []
fid_ext2 = fid_ext.copy()
fid_ext2['mean_response_wc'] = (fid_ext2['human_wc'] + fid_ext2['gpt_wc']) / 2.0
fid_ext2['response_bin'] = pd.qcut(fid_ext2['mean_response_wc'], 4, labels=['Q1','Q2','Q3','Q4'])

for model_key in MODELS:
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        sub = fid_ext2[fid_ext2['response_bin'] == q]
        if len(sub) < 8:
            continue
        h = sub[f'human_fidelity_{model_key}'].values
        g = sub[f'gpt_fidelity_{model_key}'].values
        d = cohens_d_paired(h, g)
        try:
            wilcoxon_stat, wilcoxon_p = wilcoxon(h, g)
        except Exception:
            wilcoxon_stat, wilcoxon_p = float('nan'), float('nan')
        try:
            t_stat, t_p = ttest_rel(h, g)
        except Exception:
            t_stat, t_p = float('nan'), float('nan')
        direction = 'human>' if h.mean() > g.mean() else 'gpt>'
        print(f'{model_key:15s}  {q:>5s}  {len(sub):>4d}  {h.mean():.3f}    {g.mean():.3f}    {d:+.3f}  '
              f'{wilcoxon_stat:8.3g}  {wilcoxon_p:8.2e}  {t_stat:8.3g}  {t_p:8.2e}  {direction:>9s}')
        bin_rows.append({'model': model_key, 'bin': q, 'n': len(sub),
                         'human_mean': h.mean(), 'gpt_mean': g.mean(),
                         'cohens_d': d, 'wilcoxon_stat': wilcoxon_stat,
                         'wilcoxon_p': wilcoxon_p, 't_stat': t_stat,
                         't_p': t_p, 'direction': direction})

# ── Summary bar: Cohen's d per bin per model (contextual tier only) ──────────
ctxl = [k for k, v in MODELS.items() if v['tier'] == 'contextual']
bin_df = pd.DataFrame(bin_rows)
if not bin_df.empty and len(ctxl) > 0:
    fig, axes = plt.subplots(1, len(ctxl), figsize=(3.5 * len(ctxl), 3.5), sharey=True)
    if len(ctxl) == 1:
        axes = [axes]
    for ax, key in zip(axes, ctxl):
        sub = bin_df[bin_df['model'] == key]
        colors = ['#1D9E75' if d > 0 else '#D85A30' for d in sub['cohens_d']]
        ax.bar(sub['bin'], sub['cohens_d'], color=colors)
        ax.axhline(0, color='black', lw=0.8)
        ax.set_title(key, fontsize=10)
        ax.set_xlabel('response-wc quartile')
        if ax is axes[0]:
            ax.set_ylabel(\"Cohen's d  (human − gpt)\")
    plt.suptitle(\"Fidelity gap within response-length-matched bins\\n\"
                 \"(green = human more faithful, red = GPT more faithful)\", y=1.02)
    plt.tight_layout()
    plt.show()
"""))

new_cells.append(code("""\
# 12C — Within-story homogeneity on pooled-residualised response embeddings
# Regress log(response_wc) out with ONE pooled fit across human+GPT rows,
# then recompute within-story mean pairwise cosine.

print('=== Analysis 12C (fixed): within-story homogeneity on pooled-residualised embeddings ===')
print(f'{\"Model\":15s}  {\"human (raw)\":>11s}  {\"human (resid)\":>13s}  '
      f'{\"gpt (raw)\":>10s}  {\"gpt (resid)\":>11s}  '
      f'{\"d raw\":>7s}  {\"d resid\":>8s}  {\"w_stat\":>8s}  {\"w_p\":>9s}  {\"t_stat\":>8s}  {\"t_p\":>9s}')
print('-' * 128)

hom_rows = []
fig, axl = grid(len(MODELS), ncols=4, w=4.0, h=3.5)

for ax, model_key in zip(axl, MODELS):
    H_all = EMB[model_key]['human']
    G_all = EMB[model_key]['gpt']
    wc_h_all = data['human_wc'].values.astype(float)
    wc_g_all = data['gpt_wc'].values.astype(float)

    # pooled residualisation across all response rows (human+gpt)
    H_res_all, G_res_all = residualize_pooled([H_all, G_all], [wc_h_all, wc_g_all])

    raw_hums, raw_gpts = [], []
    res_hums, res_gpts = [], []

    def _mpc(M):
        norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
        Mn = M / norms
        S = Mn @ Mn.T
        iu = np.triu_indices(len(M), 1)
        return S[iu].mean() if len(iu[0]) > 0 else float('nan')

    for sid, idx in data.groupby('story_id').groups.items():
        idx = list(idx)
        if len(idx) < 2:
            continue

        H_raw = H_all[idx]
        G_raw = G_all[idx]
        H_res = H_res_all[idx]
        G_res = G_res_all[idx]

        raw_hums.append(_mpc(H_raw)); raw_gpts.append(_mpc(G_raw))
        res_hums.append(_mpc(H_res)); res_gpts.append(_mpc(G_res))

    raw_hums = np.array(raw_hums); raw_gpts = np.array(raw_gpts)
    res_hums = np.array(res_hums); res_gpts = np.array(res_gpts)

    ok = ~(np.isnan(raw_hums) | np.isnan(raw_gpts) | np.isnan(res_hums) | np.isnan(res_gpts))
    raw_hums, raw_gpts = raw_hums[ok], raw_gpts[ok]
    res_hums, res_gpts = res_hums[ok], res_gpts[ok]

    d_raw = cohens_d_paired(raw_hums, raw_gpts)
    d_resid = cohens_d_paired(res_hums, res_gpts)
    try:
        wilcoxon_stat, wilcoxon_p = wilcoxon(res_hums, res_gpts)
    except Exception:
        wilcoxon_stat, wilcoxon_p = float('nan'), float('nan')
    try:
        t_stat, t_p = ttest_rel(res_hums, res_gpts)
    except Exception:
        t_stat, t_p = float('nan'), float('nan')

    print(f'{model_key:15s}  {raw_hums.mean():.3f}         {res_hums.mean():.3f}          '
          f'{raw_gpts.mean():.3f}        {res_gpts.mean():.3f}         '
          f'{d_raw:+.3f}    {d_resid:+.3f}  {wilcoxon_stat:8.3g}  {wilcoxon_p:9.2e}  {t_stat:8.3g}  {t_p:9.2e}')

    hom_rows.append({'model': model_key,
                     'human_raw': raw_hums.mean(), 'human_resid': res_hums.mean(),
                     'gpt_raw': raw_gpts.mean(), 'gpt_resid': res_gpts.mean(),
                     'd_raw': d_raw, 'd_resid': d_resid,
                     'wilcoxon_stat_resid': wilcoxon_stat,
                     'wilcoxon_p_resid': wilcoxon_p,
                     't_stat_resid': t_stat,
                     't_p_resid': t_p})

    long_res = pd.DataFrame({
        'cos': np.r_[raw_hums, raw_gpts, res_hums, res_gpts],
        'source': (['human_raw'] * len(raw_hums) + ['gpt_raw'] * len(raw_gpts) +
                   ['human_res'] * len(res_hums) + ['gpt_res'] * len(res_gpts)),
    })
    pal = {'human_raw': COLORS['human'], 'gpt_raw': COLORS['gpt'],
           'human_res': '#8ecfc9', 'gpt_res': '#f4a983'}
    sns.boxplot(data=long_res, x='source', y='cos', ax=ax, width=.55, palette=pal,
                order=['human_raw', 'human_res', 'gpt_raw', 'gpt_res'])
    ax.set_title(f'{model_key}\\nd_resid={d_resid:+.2f}  w_p={wilcoxon_p:.1e}  t_p={t_p:.1e}', fontsize=9)
    ax.set_xlabel(''); ax.set_ylabel('mean pairwise cos')
    ax.tick_params(axis='x', labelrotation=30, labelsize=7)

for k in range(len(MODELS), len(axl)):
    axl[k].axis('off')
plt.suptitle('Within-story homogeneity: raw vs pooled-residualised embeddings\\n'
             '(single global fit; pale bars are length-controlled)', y=1.02)
plt.tight_layout()
plt.show()
"""))

# ════════════════════════════════════════════════════════════════════════════
# TEXT OUTPUT DUMP
# ════════════════════════════════════════════════════════════════════════════

new_cells.append(md("""\
## Consolidated text output

Saves all numerical analysis results to a single text file for easy reference.
"""))

new_cells.append(code("""\
import io, contextlib, datetime

_buf = io.StringIO()

with contextlib.redirect_stdout(_buf):

    # ── Analysis 1: semantic fidelity ───────────────────────────────────
    print('=== Analysis 1: response fidelity to original (story-level) ===')
    for model_key in MODELS:
        h = story_fidelity[f'human_fidelity_{model_key}']
        g = story_fidelity[f'gpt_fidelity_{model_key}']
        wilcoxon_stat, wilcoxon_p = wilcoxon(h, g)
        t_stat, t_p = ttest_rel(h, g)
        d = cohens_d_paired(h, g)
        print(f'[{model_key:12s}] human={h.mean():.3f} gpt={g.mean():.3f} d(h-g)={d:+.2f} '
              f'wilcoxon_stat={wilcoxon_stat:.3g} wilcoxon_p={wilcoxon_p:.1e} '
              f't_stat={t_stat:.3g} t_p={t_p:.1e}')

    print()
    print('=== Cross-model summary ===')
    print(fidelity_summary.round(4).to_string(index=False))

    # ── Analysis 2: drift ───────────────────────────────────────────────
    print()
    print('=== Analysis 2: drift magnitude & direction ===')
    for model_key in MODELS:
        story_ids, tags, O, H, G = story_centroids(model_key)
        dh, dg = H - O, G - O
        mh, mg = np.linalg.norm(dh, axis=1), np.linalg.norm(dg, axis=1)
        cosang = np.sum(dh * dg, axis=1) / (np.linalg.norm(dh, axis=1) * np.linalg.norm(dg, axis=1) + 1e-12)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        wilcoxon_stat, wilcoxon_p = wilcoxon(mh, mg)
        t_stat, t_p = ttest_rel(mh, mg)
        d = cohens_d_paired(mh, mg)
        print(f'[{model_key:12s}] drift human={mh.mean():.3f} gpt={mg.mean():.3f} d(h-g)={d:+.2f} '
              f'wilcoxon_stat={wilcoxon_stat:.3g} wilcoxon_p={wilcoxon_p:.1e} '
              f't_stat={t_stat:.3g} t_p={t_p:.1e} | median angle={np.median(ang):.0f} deg')

    # ── Analysis 6: within-story homogeneity ────────────────────────────
    print()
    print('=== Analysis 6: within-story homogeneity ===')
    for model_key in MODELS:
        disp = within_story_dispersion(model_key)
        if len(disp) == 0:
            print(f'[{model_key:12s}] no multi-response stories'); continue
        wilcoxon_stat, wilcoxon_p = wilcoxon(disp['human'], disp['gpt'])
        t_stat, t_p = ttest_rel(disp['human'], disp['gpt'])
        d = cohens_d_paired(disp['human'], disp['gpt'])
        print(f'[{model_key:12s}] human={disp.human.mean():.3f} gpt={disp.gpt.mean():.3f} d(h-g)={d:+.2f} '
              f'wilcoxon_stat={wilcoxon_stat:.3g} wilcoxon_p={wilcoxon_p:.1e} '
              f't_stat={t_stat:.3g} t_p={t_p:.1e}, n={len(disp)})')

    # ── Analysis 7: distinguishability ──────────────────────────────────
    print()
    print('=== Analysis 7: human-vs-GPT distinguishability ===')
    for model_key, (mean_acc, std_acc) in accs.items():
        print(f'[{model_key:12s}] accuracy = {mean_acc:.1%} +/- {std_acc:.1%}')

    # ── Analysis 8: story identifiability ───────────────────────────────
    print()
    print('=== Analysis 8: response→original retrieval ===')
    for model_key in MODELS:
        story_ids, tags, O, H, G = story_centroids(model_key)
        def retr(R, O):
            S = R @ O.T; correct = np.diag(S); ranks = (S > correct[:, None]).sum(1)
            return (ranks == 0).mean(), (1.0 / (ranks + 1)).mean()
        th, mh = retr(H, O); tg, mg = retr(G, O); chance = 1.0 / len(O)
        print(f'[{model_key:12s}] top1 human={th:.1%} gpt={tg:.1%} | MRR h={mh:.3f} g={mg:.3f} (chance {chance:.1%})')

    # ── Analysis 10a: variance explained ────────────────────────────────
    print()
    print('=== Analysis 10a: variance explained by the 2D view ===')
    print(f'{\"Model\":15s}  {\"PC1\":>6s}  {\"PC2\":>6s}  {\"PC1+2\":>7s}  {\"PC1..4\":>7s}')
    print('-' * 50)
    for row in var_rows:
        print(f'{row[\"model\"]:15s}  {row[\"PC1\"]:.3f}  {row[\"PC2\"]:.3f}  {row[\"PC1+2\"]:.3f}    {row[\"PC1..4\"]:.3f}')

    # ── Analysis 10b: separability ──────────────────────────────────────
    print()
    print('=== Analysis 10b: source separability in full dimensions ===')
    print(f'{\"Model\":15s}  {\"silhouette\":>11s}  {\"3-class acc\":>12s}  {\"chance\":>7s}')
    print('-' * 55)
    for row in sep_rows:
        print(f'{row[\"model\"]:15s}  {row[\"silhouette_cosine\"]:+.3f}        {row[\"3class_acc\"]:.3f}        {row[\"chance\"]:.3f}')

    # ── Analysis 10c: projection test ───────────────────────────────────
    print()
    print('=== Analysis 10c: is human intermediate on the original→GPT axis? ===')
    print(f'{\"Model\":15s}  {\"orig_proj\":>9s}  {\"hum_proj\":>9s}  {\"gpt_proj\":>9s}  {\"intermediate?\":>13s}  {\"p\":>8s}')
    print('-' * 75)
    for row in proj_rows:
        print(f'{row[\"model\"]:15s}  {row[\"orig_mean\"]:+.3f}     {row[\"hum_mean\"]:+.3f}     {row[\"gpt_mean\"]:+.3f}     '
              f'{\"YES\" if row[\"intermediate\"] else \"NO\":>13s}  {row[\"p\"]:.4f}')

    # ── Analysis 10d: axis characterisation ─────────────────────────────
    print()
    print('=== Analysis 10d: what does PC1 encode? (length confound check) ===')
    print(f'{\"Model\":15s}  {\"PC1~length r\":>13s}  {\"PC2~length r\":>13s}  {\"PC1~source r\":>13s}')
    print('-' * 60)
    for row in char_rows:
        print(f'{row[\"model\"]:15s}  {row[\"PC1_vs_length\"]:+.3f}          {row[\"PC2_vs_length\"]:+.3f}          {row[\"PC1_vs_source\"]:+.3f}')
    print()
    print('Note: |r| > 0.5 for PC1~length means the source separation likely reflects')
    print('      text-length differences. Rerun PCA on length-matched subsets to check.')

out_path = Path('response_analysis_text_output.txt')
header = (f'Multi-embedding response analysis — text output\\n'
          f'Generated: {datetime.datetime.now().strftime(\"%Y-%m-%d %H:%M:%S\")}\\n'
          f'{\"=\" * 60}\\n\\n')
out_path.write_text(header + _buf.getvalue(), encoding='utf-8')
print(f'Saved → {out_path.resolve()}')
print(_buf.getvalue())
"""))

# ════════════════════════════════════════════════════════════════════════════
# Apply changes to notebook
# ════════════════════════════════════════════════════════════════════════════

with open(NOTEBOOK, 'r', encoding='utf-8') as f:
    nb = json.load(f)

nb['cells'].extend(new_cells)

with open(NOTEBOOK, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f'✓ Appended {len(new_cells)} cells to {NOTEBOOK}')
print(f'  Total cells now: {len(nb["cells"])}')
