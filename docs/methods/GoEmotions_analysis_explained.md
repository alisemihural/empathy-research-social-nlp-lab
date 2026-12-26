# Code Explanation: `GoEmotion/story_retellings_goemotions.ipynb`

## Purpose

This is a compact, single-analysis notebook: it runs every text (original stories, human retellings, GPT-4o retellings) through Sam Lowe's fine-tuned RoBERTa **GoEmotions** classifier (`SamLowe/roberta-base-go_emotions`, 28-way multi-label emotion classification trained on Google's GoEmotions dataset), assigns each text its single highest-probability ("top") emotion, and compares the resulting emotion-assignment distributions across the three sources.

## Data pipeline (Cells 1–3, identical to the BERTopic notebook)

- **Cell 1**: sets `PROJECT_DIR` and `os.chdir`s into it.
- **Cell 2**: standard imports (`pandas`, `numpy`, `seaborn`, `matplotlib`, `empath.Empath`, various `scipy.stats` tests, `statsmodels` FDR) — again, most of these (Empath, the stats tests) are unused leftovers from the shared boilerplate; only `pandas`/`numpy`/`matplotlib`/`seaborn` are actually exercised in this notebook.
- **Cell 3**: loads `part2_df_out_raw_08-06.xlsx`, selects/renames the same seven columns as the other notebooks (`story_id`, `story_tag`, `human_emp_score`, `gpt_emp_score`, `original_story`, `human_retell`, `gpt_retell`), coerces empathy scores to numeric, filters `story_tag` to `pos`/`neg`, drops rows with missing values, and prints summary counts. This produces the same reader-level `data` table used throughout the project.

## GoEmotions scoring (Cell 4)

### 1. Building the scoring corpus
Three frames are built and concatenated into `go_emotion_texts`:
- `go_originals`: one row per unique `story_id` (`.agg({'story_tag':'first','original_story':'first'})`), labeled `source='Original'`.
- `go_human_retells`: one row per reader-row, `text = human_retell`, `source='Human retell'`.
- `go_gpt_retells`: one row per reader-row, `text = gpt_retell`, `source='GPT retell'`.

Text is stripped and empty rows dropped. Note that, unlike the human/GPT frames (one row per reader), the `Original` frame is deduplicated to one row per story — so the three sources are **not evenly weighted by row count**; `Original` appears once per story while `Human retell`/`GPT retell` appear once per reader-row (multiple times per story). The per-source counts are printed so this imbalance is visible.

### 2. Model loading and inference
- `GO_EMOTIONS_MODEL = 'SamLowe/roberta-base-go_emotions'`, batch size 16, max sequence length 256 tokens.
- Loads the tokenizer and `AutoModelForSequenceClassification` onto CUDA if available, else CPU; sets the model to `eval()` mode.
- `go_labels` is built from the model's `config.id2label`, giving the ordered list of the 28 GoEmotions labels (27 discrete emotions + `neutral`).
- `predict_go_emotion_scores(texts, batch_size, max_length)`: batches texts through the tokenizer (`padding=True, truncation=True`), runs a forward pass under `torch.no_grad()`, and applies **`sigmoid`** (not softmax) to the logits — this is the standard GoEmotions setup, since it's a multi-label problem where a text can plausibly express multiple emotions simultaneously, not a single mutually-exclusive class. Batches are stacked with `np.vstack`.

### 3. Building the scored table
- `go_score_values` = the full `(n_texts, 28)` sigmoid-probability matrix.
- `go_score_frame` wraps this in a DataFrame with `go_labels` as columns.
- `go_emotion_scores` concatenates the text metadata with the score columns.
- `assigned_emotion` = `idxmax(axis=1)` — the single label with highest sigmoid probability per text (i.e., "top emotion" despite this being a multi-label model; the notebook simplifies to a one-hot top-1 assignment for aggregate comparison).
- `assigned_emotion_probability` = the corresponding max probability value.
- Saved to `retell_goemotions_scores.csv` — the full per-text score table.

### 4. Aggregating to source-level emotion-share distributions
- `go_assignment_details`: counts of texts per `(source, assigned_emotion)` pair, joined against each source's total text count to compute `mean_assigned_emotion` = the **share of that source's texts assigned to that emotion** (since each text contributes exactly one "1" to exactly one emotion, the group mean of a one-hot indicator equals the proportion assigned to that label). Saved to `retell_goemotions_assignment_details.csv`.
- `go_emotion_summary`: this table pivoted to `emotion × source`, reindexed against the full 28-label list (filling any emotion with zero assignments in a given source as `0.0`). Saved to `retell_goemotions_summary.csv`.

### 5. Comparison table and heatmap
- `go_emotion_comparison`: the summary table with three derived difference columns — `human_minus_original`, `gpt_minus_original`, `gpt_minus_human` — sorted descending by `gpt_minus_human` so the emotions where GPT and human retellings diverge most are shown first. Displayed in full.
- A heatmap (`seaborn.heatmap`, `YlOrRd` colormap, annotated with 3-decimal values) shows the full `emotion × source` share matrix, sized proportionally to the number of emotion rows (`0.38 * len(go_emotion_summary)`).

### 6. Sanity check and preview
`assert np.allclose(go_emotion_summary.sum(axis=0).values, 1.0)` — since every text is assigned to exactly one emotion, each source's column of shares must sum to 1.0; this assertion catches any aggregation bug. Finally, a small preview of `go_emotion_scores` (`story_id`, `story_tag`, `source`, `assigned_emotion`, `assigned_emotion_probability`) is displayed.

## Key methodological notes
- **Sigmoid, not softmax**: preserves GoEmotions' native multi-label semantics during scoring, even though the notebook then collapses to a single top-1 label per text for the aggregate comparison — a text with two co-equal high emotions still only "votes" for one in this summary.
- **Unequal source weighting**: `Original` is one row per story; `Human retell`/`GPT retell` are one row per reader — so the "share of texts assigned to X" comparison is measuring different populations (unique stories vs. reader-level retellings), not perfectly matched samples. No story-level aggregation or pairing is done here (contrast with the LIWC/Empath notebooks, which explicitly aggregate to story-level to avoid pseudoreplication).
- **No paired statistical test** is run in this notebook — it's a descriptive comparison of aggregate emotion-share distributions, not a per-story paired hypothesis test.
- **Outputs written to disk**: `retell_goemotions_scores.csv`, `retell_goemotions_assignment_details.csv`, `retell_goemotions_summary.csv` (all saved to the project root, since `os.chdir` was called in Cell 1).
