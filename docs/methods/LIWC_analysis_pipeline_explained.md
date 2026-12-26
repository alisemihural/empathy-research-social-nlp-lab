# Code Explanation: `LIWC/liwc_analysis_pipeline_v3.ipynb`

## Purpose

This notebook compares **LIWC-22** (Linguistic Inquiry and Word Count) psycholinguistic profiles across the original stories, human retellings, and GPT retellings, using externally generated LIWC-22 export CSVs (LIWC-22 is a licensed desktop tool; its output isn't computed inline in Python — the notebook *consumes* its exports). It's built as a reusable pipeline of helper functions applied identically to two parallel analyses: **Part 1 — Retells** (data available) and **Part 2 — Responses** (LIWC exports not yet available at the time this notebook was written). A standalone third analysis (Cell 13) produces a large three-panel effect-size bar chart across *all* nonzero LIWC-22 categories.

## Setup (Cell 1)

- Standard imports plus `wilcoxon`, `ttest_rel`, `spearmanr` from scipy and `multipletests` from statsmodels.
- `LIWC_DIR = Path('LIWC')`, `META_PATH = Path('part2_df_out_raw_08-06.xlsx')`.
- `RETELL_PATHS`: the three retell-stage LIWC-22 exports — `original story-LIWC-22.csv`, `Retell_1(human)-LIWC-22.csv`, `Retell_2(GPT)-LIWC-22.csv`.
- `RESPONSE_PATHS`: the analogous response-stage triple, but note the `'orig'` key reuses the **same** `original story-LIWC-22.csv` file as `RETELL_PATHS` (the original story doesn't change between the retell and response stages; only `Response_1(human)-LIWC-22.csv` and `Response_2(GPT)-LIWC-22.csv` differ). As documented in the intro markdown (Cell 0), these two response files were not available at the time this version was written, so Part 2 is designed to no-op gracefully until they're dropped into `LIWC/`.
- `CORE_LIWC`: a curated list of ~29 LIWC-22 category codes chosen for the core statistical tests — covering the summary variables (`Analytic`, `Clout`, `Authentic`, `Tone`), psychological processes (`affiliation`, `achieve`, `power`, `cogproc`, `insight`, `cause`, `tentat`, `certitude`), emotion (`emotion`, `emo_pos`, `emo_neg`, `emo_anx`, `emo_anger`, `emo_sad`), social/relational (`social`, `family`, `friend`), health/mortality (`health`, `wellness`, `mental`, `death`), motivation (`reward`, `risk`), and time-orientation (`focuspast`, `focuspresent`, `focusfuture`) categories.

## Shared helper functions (Cells 2–10)

These are defined once and reused by both Part 1 and Part 2 (and would apply identically to any future third text-type comparison).

### Loading and alignment (Cell 3)
- `prepare_liwc_table(df, prefix)`: strips column-name whitespace, requires a `Segment` column (LIWC-22's per-row text identifier), adds a positional `row_id`, coerces every non-identifier column to numeric, and prefixes all metric columns with `{prefix}_` (e.g. `orig_Analytic`, `hum_Tone`).
- `load_and_align(paths, label)`: checks all three files exist (returns `(None, missing_list)` if not, so the caller can skip gracefully — this is exactly the mechanism that lets Part 2 no-op until its files exist); verifies all three CSVs have the same row count (raises otherwise, since LIWC-22 exports must be row-aligned — row *N* in each file corresponds to the same reader/story); merges the three prefixed tables on `(row_id, liwc_segment)` with `validate='one_to_one'` (fails loudly on any misalignment); and derives a synthetic `story_id` by grouping on all `orig_*` columns (`paired.groupby(orig_metric_cols, sort=False).ngroup()`) — i.e., rows sharing an identical original-story LIWC feature vector are assumed to be repeated reader-rows of the same story. This is a reasonable proxy since the original story's LIWC profile doesn't change across readers, though it would misgroup two genuinely distinct stories that happen to produce numerically identical LIWC vectors (extremely unlikely in practice given 90+ continuous features).

### Metadata join (Cell 4)
- `pick_column(df, candidates)`: case-insensitive/whitespace-insensitive column lookup, tries each candidate name in order.
- `join_metadata(paired, label, meta_path)`: if the metadata Excel file exists and has the same row count as the LIWC table, joins in `story_tag` (from `tag`/`story_tag`), `human_emp_score` (from `Empathy`), and `gpt_emp_score` (from `GPT_Empathy`) by row-position alignment (`row_id`). If the file is missing or row counts mismatch, it degrades gracefully by setting `story_tag='all'` for every row rather than failing.

### Feature selection and story-level aggregation (Cell 5)
- `select_features(paired)`: `liwc_features` = every `orig_*` metric that also has matching `hum_*`/`gpt_*` columns (i.e., is present in all three sources); `core_features` = the intersection of `CORE_LIWC` with `liwc_features`, falling back to using *all* `liwc_features` if fewer than 10 core categories are available.
- `aggregate_to_story(paired, liwc_features, label)`: this is the pseudoreplication fix. Because `paired` has one row per reader (multiple readers per story), naively running paired tests on it would treat repeated observations of the same story as independent — inflating statistical power artificially. Instead, this aggregates to one row per `story_id`: `orig_*` features use `.first()` (they're constant within a story — the same original text is scored once), `hum_*`/`gpt_*` features use `.mean()` (averaging across readers' retellings of that story), and `story_tag`/empathy scores are aggregated the same way (`first`/`mean` respectively).
- `story_groups(story)`: returns `['all'] + [unique story_tag values]` — so every downstream test runs once on the pooled data and once per polarity subgroup.

### Three-way paired tests with FDR correction (Cell 6)
- `paired_stats(a, b, name_a, name_b, feature)`: computes the mean difference, paired Cohen's *d* (`mean(diff)/sd(diff)`, `NaN` if the difference has zero variance), Wilcoxon signed-rank test, and paired t-test between two same-length paired arrays.
- `run_three_way_tests(story, core_features, label)`: for every group (`all`, `pos`, `neg`) and every core feature, runs **three** pairwise comparisons — human vs. gpt, human vs. original, gpt vs. original — via `paired_stats`. Then applies Benjamini-Hochberg FDR correction (`multipletests(..., method='fdr_bh')`) **within each `(group, comparison)` family** separately (i.e., the ~29 human-vs-gpt tests within the `pos` group get their own FDR correction, distinct from the ~29 human-vs-original tests in that same group) — this is the statistically correct scope for FDR, since each family is a separate hypothesis-testing "experiment." Results are sorted by group, comparison, then FDR-adjusted q-value, then |Cohen's d| descending. Saved to `liwc_{label}_three_way_paired.csv`.

### Fidelity to original (Cell 7)
- `per_row_cosine(A, B)`: row-wise cosine similarity between two feature-vector matrices, guarding against zero-norm vectors (returns 0.0 rather than dividing by zero).
- `compute_fidelity(story, core_features, label)`: builds `core_features`-dimensional vectors per story for human, gpt, and original; computes cosine similarity of human→original and gpt→original (`cos_human_orig`, `cos_gpt_orig`), and L1 distance likewise (mean absolute per-feature difference); `fidelity_gap = cos_human_orig - cos_gpt_orig` (positive = human's LIWC profile more closely resembles the original). Then, per group, runs paired Wilcoxon/t-test/Cohen's *d* on the two fidelity metrics, and determines `who_is_closer_to_original` (human wins on cosine if its mean is higher; on L1 distance, human wins if its mean is *lower* — this asymmetry is handled explicitly in the boolean logic). Saved to `liwc_{label}_fidelity_summary.csv`.

### Amplification (Cell 8)
`compute_amplification(story, core_features, label)`: for each feature, computes `human_minus_orig` and `gpt_minus_orig` (the mean shift from the original), their gap (`gpt_human_gap`), and a categorical `pattern` label — `'GPT_amplifies'` if GPT shifts more than human by >0.05, `'HUMAN_amplifies'` if the reverse, else `'similar'`. This is a secondary, simpler lens than the fidelity/cosine analysis: it looks at *direction and magnitude of change* per feature rather than *overall profile similarity*. Sorted by `gpt_human_gap` descending; saved to `liwc_{label}_amplification.csv`.

### Empathy correlations (Cell 9)
`empathy_correlations(story, label)`: if `human_emp_score`/`gpt_emp_score` are present (i.e., metadata join succeeded), runs Spearman correlations between each empathy score and (a) cosine-to-original for human, (b) cosine-to-original for gpt, and (c) the fidelity gap — separately for reader-rated empathy and GPT-rated empathy. This tests whether higher-empathy stories are retold with LIWC profiles more/less faithful to the original.

### Visualizations (Cell 10)
Four plotting functions, each labeled by `label` (`'retell'` or `'response'`) in its title:
- `plot_fidelity`: side-by-side boxplots of cosine similarity and L1 distance, human vs. gpt.
- `plot_amplification`: horizontal bar chart of the top-25 features by |GPT-human gap| in amplification, showing `human_minus_orig` vs `gpt_minus_orig` side by side.
- `plot_raw_means`: horizontal bar chart of the top-25 features by |gap| in *raw* mean values (not amplification-relative), human vs. gpt.
- `plot_heatmap_by_tag`: for a curated subset of interpretable core features (`Analytic, Clout, Authentic, Tone, emotion, emo_pos, emo_neg, social, family, friend, risk, reward`), draws side-by-side heatmaps (one per story-tag group) of original/human/gpt mean values, sharing a common color scale across groups for visual comparability. Skips gracefully if fewer than 4 of these features are available, or if there's only one (or no) `story_tag` group.

### Orchestrator (`run_full_liwc_analysis`, end of Cell 10)
Ties every helper together for one text-type (`'retell'` or `'response'`): load & align → join metadata → select features → aggregate to story → run three-way tests → compute fidelity → compute amplification → run empathy correlations → all four plots. Returns `(story_df, results_dict)`, or `(None, None)` if the required LIWC exports are missing (printing which files are absent).

## Part 1 — Retells (Cells 11–12)

Cell 11 (markdown) documents that all three retell-stage exports are present (2,254 reader-level rows each). Cell 12 calls `run_full_liwc_analysis(RETELL_PATHS, 'retell')` and, if successful, displays the top 30 rows of the three-way test results, the full fidelity summary, and the top 30 amplification rows.

**Note:** the notebook's title markdown (Cell 0) describes a symmetric "Part 2 — Responses" section that would call `run_full_liwc_analysis(RESPONSE_PATHS, 'response')` once those exports exist — but no such cell is actually present in this version of the notebook. The pipeline is fully wired to support it (that's the entire point of factoring the logic into `run_full_liwc_analysis`), but Part 2 has not yet been added as an executable cell here.

## Standalone: three-way comparison across *all* nonzero LIWC categories (Cell 13)

This is a self-contained cell (re-imports its own dependencies) that produces a single large, publication-style figure independent of the helper-function pipeline above:

1. Reloads the three retell-stage LIWC CSVs directly (not reusing `RETELL_PATHS`/`load_and_align`).
2. Takes the **intersection of columns present in all three files**, excluding `Segment`, coercing to numeric with `fillna(0.0)`.
3. `FEATURES` = every candidate column that is *not all-zero* in every source (i.e., has some nonzero signal somewhere) — this can include many more categories than `CORE_LIWC`, since it's unrestricted.
4. Builds a synthetic `story_id` via `pd.factorize` on the tuple of original-story feature values (same logic as `load_and_align`, reimplemented locally) and aggregates each source to story level (`first` for original, `mean` for human/gpt).
5. `paired_cohens_d(left, right)`: vectorized paired Cohen's *d* across all features at once, clipped to `[-1, 1]` for plotting stability.
6. Three panels are compared: **(human, gpt)**, **(original, human)**, **(original, gpt)** — each rendered as a horizontal bar chart (`draw_panel`) where bar color encodes sign and magnitude (blue = favors the left-named source, red = favors the right-named source, using `Blues`/`Reds` colormaps scaled by `|d|`), with per-bar numeric labels, dashed reference lines at *d* = ±1, and column headers naming which side each direction favors.
7. The final figure stacks all three panels side-by-side, sharing the y-axis (feature list), sized dynamically by feature count (`figure_height = max(18, 0.25*len(FEATURES))`), captioned to clarify that negative values favor the left source and effects are clipped to ±1.

This cell is effectively a denser, more visual, all-categories companion to the `core_features`-restricted `run_three_way_tests`/`plot_raw_means` outputs from the pipeline above.

## Key methodological notes
- **Pseudoreplication control** is the recurring theme: every statistical test in this notebook operates on story-level aggregates, never raw reader-rows, specifically to avoid treating multiple readers of the same story as independent samples.
- **FDR correction scope**: always applied within `(group, comparison)` families, never globally across all groups/comparisons/features at once — this keeps the correction appropriately conservative without being overly punishing for unrelated hypothesis families.
- **Graceful degradation** is a first-class design goal: missing LIWC files, missing metadata, or too few core features all produce informative print statements and safe fallbacks rather than exceptions, so the notebook can be run in a partially-populated environment (e.g., before the response-stage LIWC exports exist).
- **Two lenses on "similarity to original"**: fidelity (cosine/L1 similarity of the *whole* feature vector) and amplification (per-feature *directional shift* relative to original) are deliberately kept separate — a text can shift a feature strongly (high amplification) while still being cosine-similar overall if other features compensate, or vice versa.
