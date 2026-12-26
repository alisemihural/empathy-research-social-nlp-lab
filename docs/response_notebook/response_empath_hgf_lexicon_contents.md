# Responses: Empath and HGF lexicons

Contents of `code/responses/response_empath_hgf_lexicon.ipynb`. Each numbered section below is the header comment at the top of the matching code cell, in notebook order.

## 1. Setup: imports and output folders

Loads the libraries and sets where results are saved: comparison/test results go to `RESULTS_DIR`, and per-text feature values go to `FEATURES_DIR`.

## 2. Load and clean the data

Reads the raw Excel file, keeps the story id, story tag (pos/neg), the reader's and GPT's empathy scores, and the human (`Response_1`) and GPT responses, and gives them clearer names. Only positive and negative stories are kept, and rows missing a score or a response are dropped. Each remaining row is one reader's response paired with the GPT response for the same story.

## 3. Text preprocessing

Defines how text is split into words (lowercase, letters and digits only), a word counter, and a helper that turns a count into a rate per 100 words. It adds the word count of every human and GPT response to the table and shows a summary of response lengths.

## 4. Empath features

Scores every human and GPT response on 20 Empath categories, grouped into emotional distress (sadness, suffering, pain, fear, shame, nervousness), positive emotion (joy, optimism, love, affection), compassion/support (sympathy, help, healing, giving, trust) and social connection (family, friends, communication, meeting, listen). Each score is the number of category words per 100 words. The new columns start with `hum_` or `gpt_`. Summary statistics for the first three categories are saved to `empath_feature_density_descriptives.csv`.

## 5. WWBP empathy and distress lexicon features

Loads the WWBP empathy and distress word lists, where each word has a rating from 1 to 7. For every response it computes: the average rating of the words found in each list (weighted mean, on the 1-7 scale), the number of strongly rated words (rating >= `HF_THRESHOLD` = 4.5) per 100 words (density), and the share of words found in the empathy list (coverage). Columns start with `hum_wwbp_` or `gpt_wwbp_`. If the lexicon files are missing, these features are skipped.

## 6. Save the per-response features

Saves every response's Empath and WWBP values to `response_empath_features.csv`, one row per response. source says whether it is the human or GPT response, `row_id` links back to the original data row, and `word_count` and text are included. No comparisons are made here.

## 7. Paired comparisons: human vs GPT

Compares each feature between a reader's response and the GPT response for the same row. For each feature it reports both means, the mean difference, Cohen's d (positive = human higher), a Wilcoxon signed-rank test and a paired t-test, and an FDR-corrected q-value (Benjamini-Hochberg) to account for testing many features. This is done separately for positive and negative stories (saved to `response_targeted_comparisons_by_tag.csv`) and for all stories together (saved to `response_targeted_comparisons_all_stories.csv`).

## 8. Mann-Whitney U tests: human vs GPT

Repeats the human-vs-GPT comparison with the Mann-Whitney U test, which treats the two groups as independent instead of paired. Run separately for positive and negative stories, with FDR-corrected q-values. Saved to `response_mann_whitney.csv`.

## 9. Empath summary table

For each Empath category, gives the average human and GPT score across all responses and the GPT-minus-human gap. pattern is `GPT_higher` or `HUMAN_higher` when the gap is larger than 0.05 per 100 words, otherwise similar. Saved to `response_human_vs_gpt_empath.csv`.

## 10. Relationship with empathy scores

Checks two questions with Spearman correlations. (a) Do six key Empath categories in the responses go up or down with the reader's empathy score (column E) or GPT's reported empathy score (column O)? (b) Do the reader's and GPT's empathy scores agree with each other? Saved to `response_empathy_correlations.csv`.

## 11. Plot: Empath category averages

Horizontal bar chart of the average human and GPT score for each Empath category, using the summary table above.

## 12. Plot: heatmap of significant Empath categories by story tag

For positive and negative stories separately, finds the Empath categories where human and GPT responses differ significantly (paired Wilcoxon p < 0.05, not FDR-corrected) and shows their average human and GPT scores as a heatmap. Both panels use the same colour scale so they can be compared.

## 13. Plot: WWBP averages

Bar chart of the average human and GPT value for each WWBP feature (weighted means and densities). The averages are saved to `response_wwbp_summary.csv`. Only runs if the WWBP features were created.
