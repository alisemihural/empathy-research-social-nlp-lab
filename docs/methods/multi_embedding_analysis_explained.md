# Code Explanation: embedding notebooks

Notebooks: `code/story_retellings/retell_embedding_analysis.ipynb` (original vs human vs GPT retellings) and `code/responses/response_embedding_analysis.ipynb` (human vs GPT responses). Both share the worker in `code/story_retellings/_embed_workers.py`.

## Purpose

Compare the wording of human and GPT-4o texts in word-embedding space. Two static models are used: word2vec (`word2vec-google-news-300`) and GloVe (`glove-wiki-gigaword-300`). A text's vector is the mean of the vectors of its known words, scaled to length 1, so the cosine between two texts is their dot product. Word order and context are ignored, so the results describe word choice more than sentence meaning.

## Data and unit of analysis

- **Input:** the same cleaned files as the Empath and LIWC notebooks, read through `utils/constants.py`. Retellings join `clean_human_retell_data.csv` and `clean_gpt_retell_data.csv` on `row_id` (2,254 reader rows, 668 stories). Responses read `filtered_responses.csv` and add a 1-based `row_id`, as the Empath response notebook does (2,253 reader rows, 668 stories).
- **Unit:** every test runs on reader rows, with nothing averaged within a story. In the retellings, the original story's vector repeats for every reader of that story.
- **Tests:** paired Wilcoxon signed-rank and paired t-tests, with Cohen's d for paired data (`paired_test`). In the responses, positive and negative stories are compared with a Mann–Whitney test. Rows from one story are not independent, so the p-values are smaller than a test that accounted for clustering by story would give. They are not corrected for multiple comparisons.
- **Word counts** use the same tokenizer as the embeddings (`\b\w+\b`, lowercased).

## Embedding (sections 3–4)

`static_embed_worker` loads a gensim model and mean-pools each text's in-vocabulary tokens. A text with no known words gets a zero vector (one human response, story `ID1095_vid4`). Each model runs in its own process (`ProcessPoolExecutor` with `spawn`) so its several GB of memory are freed afterwards. The vectors are saved per model and source to `data/processed/features/embedding/<story_retellings|responses>/<model>/row_level_<retell|response>_<source>_multi_embedding_vectors_<model>.csv`, with `row_id` and `story_id`.

## Shared helpers (section 5)

- `paired_test(a, b, names)`: means, medians, Cohen's d for paired data, Wilcoxon and t-test statistics and p-values, and the share of rows where the first value is higher.
- `remove_length(blocks, word_counts)`: one linear regression of every embedding dimension on log(1 + word count), fitted on all blocks together, and returns the residuals. A pooled fit removes the effect of length within the data without removing the between-source differences that are being tested.
- `human_projection(O, H, G)` (retellings only): places each human vector on the line from the average original (0) to the average GPT vector (1).

## Retelling analyses

| Section | What it computes | Output (`results/embeddings/story_retellings/`) |
|---|---|---|
| 6. Similarity between sources | Per-row cosines: human vs original, GPT vs original, human vs GPT. Tests human-orig vs gpt-orig, and human-gpt vs each of them, on all rows and by story tag | `row_level_embedding_similarity_all_pairs.csv`, `source_level_embedding_fidelity_summary_reader_rows.csv`, figures 01–02 |
| 7. Drift | Distance of each retelling from its original, human vs GPT, and the angle between the two drift vectors | `source_level_embedding_drift_summary.csv`, figure 03 |
| 8. Distinguishability and story matching | Logistic regression human vs GPT with `GroupKFold(5)` by story (chance 50%); share of rows whose retelling is closest to its own original out of 668 (top-1), and mean reciprocal rank | `source_level_embedding_distinguishability.csv`, `source_level_embedding_story_matching.csv`, figure 04 |
| 9. Map of the embedding space | On the stacked original/human/GPT vectors, raw and with length removed: PCA variance and scree, cosine silhouette, 3-class logistic regression by story (chance 33%), human position with one-sided Wilcoxon tests (above 0, below 1; the larger p is reported), LDA centres (raw); PCA checks within retell-length quartiles | `source_level_embedding_pca_variance.csv`, `..._pca_scree.csv`, `..._source_separability.csv`, `..._lda_centroids.csv`, `..._pca_by_retell_length_quartile.csv`, figure 05 |
| 10. Fidelity with length controlled | The section 6 test within quartiles of the row's average retelling length, and on rows where the two retellings are within 10% of each other's length | `source_level_embedding_fidelity_length_matched.csv` |

## Response analyses

| Section | What it computes | Output (`results/embeddings/responses/`) |
|---|---|---|
| 6. Human–GPT similarity | Per-row cosine between the human and GPT response, overall and by story tag, with a Mann–Whitney test of positive vs negative | `row_level_embedding_similarity_all_pairs.csv`, `source_level_embedding_similarity_summary_reader_rows.csv`, figure 01 |
| 7. Distinguishability | Logistic regression human vs GPT with `GroupKFold(5)` by story | `source_level_embedding_distinguishability.csv`, figure 02 |
| 8. Map of the embedding space | On the stacked human/GPT vectors, raw and with length removed: PCA variance and scree, cosine silhouette, and for each source the positive/negative split (share of row vectors on the correct side of the midpoint between the positive and negative averages, on PC1 or PC2, whichever separates them better) | `source_level_embedding_pca_variance.csv`, `..._pca_scree.csv`, `..._pca_polarity_split.csv`, figure 03 |

Both notebooks also save `source_level_word_count_table.csv`. Figures go to `figures/` inside each results folder. The findings are written up in `docs/retell_notebook/RETELL_EMBEDDING_ANALYSIS.md` and `docs/response_notebook/RESPONSE_EMBEDDING_ANALYSIS.md`.
