# Embedding Similarity Across Narrative Sources

## QUESTION

In each reader row, which retelling stays closer to the original in word-embedding space, the human or the GPT-4o one? How similar are the two retellings to each other, and can they be told apart?

## SUMMARY

Human retellings are clearly closer to the original stories than GPT-4o retellings are. With word2vec, the mean cosine to the original is 0.867 for human retellings and 0.801 for GPT-4o (d = 1.06), and the human retelling is closer in 87% of reader rows. GloVe gives the same result (0.953 against 0.928, d = 1.00, 86% of rows). The gap is the same size for positive and negative stories, and it remains in rows where the two retellings have similar lengths. A simple classifier tells the two sources apart about 98% of the time. Both models used here average the vectors of single words, so these results describe word choice more than sentence meaning.

## METHOD

DATA: The analysis uses 2,254 reader rows covering 668 unique stories: 1,150 rows (341 stories) tagged positive and 1,104 rows (327 stories) tagged negative. Each row pairs one original story with one reader's retelling of it and a GPT-4o retelling made for that row. The originals average about 291 words, human retellings about 63 and GPT-4o retellings about 71. The GPT-4o lengths are much more uniform (SD 9, against 27 for humans). As in the Empath and LIWC analyses, every test is run on reader rows: each row is one observation (n = 2,254), and nothing is averaged within a story first.

HOW THE EMBEDDINGS WORK: word2vec (`word2vec-google-news-300`) and GloVe (`glove-wiki-gigaword-300`) give each word a 300-number vector, placed so that words used in similar contexts are close together. Each text is lowercased and split into words, and the vectors of all known words are averaged into one vector of length 1. Word order and context are ignored, and common words such as "the" and "they" count as much as content words. Averaged vectors are all fairly similar, so raw cosines are high, especially for GloVe. Compare sources within a model, not raw values between models.

COMPARISONS: All comparisons are made within a reader row:

- **Cosine similarity** measures how close two texts are: 1 means the same direction in embedding space. Each row gives three cosines: human retelling vs original, GPT-4o retelling vs original, and human vs GPT-4o retelling.
- **Drift** is the straight-line distance between a retelling's vector and the original's. The angle between the human and GPT-4o drifts shows whether both moved the same way (0°) or in unrelated directions (90°).
- **Distinguishability** is the accuracy of a logistic regression that labels each retelling as human or GPT-4o, with all texts from one story kept in the same fold (chance = 50%).
- **Story matching** asks how often a row's retelling is closer to its own original than to the other 667 originals.

Human and GPT-4o values were compared with a paired Wilcoxon signed-rank test, with Cohen's d for paired data as the effect size. Where length is "removed", the part of each vector that log word count can predict was subtracted, using one regression for all sources together. The analysis is in `code/story_retellings/retell_embedding_analysis.ipynb`, which reads the same cleaned data as the Empath and LIWC notebooks: figures 1–2 come from section 6, figure 3 from section 7, figure 4 from section 8 and figure 5 from section 9, and the length checks are in sections 9 and 10.

## RESULT

### 1. Similarity between the three sources

Both models give the same order. Human retellings are closest to the original, the two retellings come next, and GPT-4o retellings are furthest from the original. The human retelling is closer to the original than the GPT-4o retelling in 87% of rows with word2vec and 86% with GloVe. The two retellings are also closer to each other than GPT-4o is to the original (d = 0.77 and 0.71). This agrees in direction with LIWC, where human retellings were also closer (cosine 0.807 against 0.752). Empath showed little difference in cosine, so the gap appears more clearly in overall wording than in Empath's topic and emotion categories.

![Cosine similarity between original, human and GPT-4o texts](../../results/embeddings/story_retellings/figures/01_embedding_cosine_similarity_between_sources.png)

| Model | Human vs Original, mean (median) | GPT-4o vs Original, mean (median) | Human vs GPT-4o, mean (median) | Human vs GPT-4o test (closeness to original) |
| :---- | ----: | ----: | ----: | :---- |
| word2vec | 0.867 (0.870) | 0.801 (0.804) | 0.842 (0.849) | d = 1.06; Wilcoxon p < 10⁻³⁰⁰ |
| GloVe | 0.953 (0.955) | 0.928 (0.930) | 0.945 (0.949) | d = 1.00; Wilcoxon p < 10⁻³⁰⁰ |

### 2. Similarity by story polarity (rows from positive vs negative stories)

The human advantage does not depend on the emotional direction of the story. With word2vec, human retellings average 0.867 in rows from positive stories and 0.868 in rows from negative ones, while GPT-4o averages 0.806 and 0.797 (d = 1.03 and 1.11). GloVe shows the same pattern (d = 0.96 and 1.03). The human retelling is closer in 85–87% of rows in every group.

![Cosine similarity by story polarity](../../results/embeddings/story_retellings/figures/02_embedding_cosine_similarity_by_story_polarity.png)

### 3. Drift from the original

GPT-4o retellings move further from the original. The mean distance is 0.503 for human retellings and 0.626 for GPT-4o with word2vec (d = −1.05), and 0.299 against 0.376 with GloVe (d = −1.01). The human retelling drifts less in 87% of rows with word2vec and 86% with GloVe. The two drifts are partly aligned, with a median angle of 56° for word2vec and 55° for GloVe, and about 98% of angles are below 90°. Both retellings therefore share part of the change, which fits both being short third-person summaries, but each also moves in its own direction.

![Distance and direction of drift from the original](../../results/embeddings/story_retellings/figures/03_embedding_drift_from_original.png)

### 4. Distinguishability and story matching

A classifier separates human from GPT-4o retellings with 98.6% accuracy using word2vec and 97.8% using GloVe, so GPT-4o has a consistent wording signature even in averaged word vectors. Human retellings also keep more of what identifies a particular story. A human retelling is closest to its own original (out of 668) in 20.6% of rows with word2vec and 14.6% with GloVe, against 13.1% and 5.6% for GPT-4o. All four are far above chance (0.15%).

![Classifier accuracy and matching of retellings to their own story](../../results/embeddings/story_retellings/figures/04_embedding_distinguishability_and_story_matching.png)

### 5. Map of the embedding space (PCA)

In the raw map the three sources form separate groups, with human retellings between the originals and GPT-4o. On a line from the average original (0) to the average GPT-4o retelling (1), human retellings sit at 0.51 with both models. In the full 300 dimensions the three sources are also separable: the silhouette is +0.27 with both models, and a three-way classifier is right 95% (word2vec) and 93% (GloVe) of the time (chance 33%). The in-between position disappears once length is removed: human retellings move to the other side of the originals (−0.30 and −0.28) and overlap with them, while GPT-4o stays apart, and the silhouette falls to +0.08. The "human in between" pattern should therefore not be reported as a finding about meaning. The map shows only part of the structure, 35–38% of the variance in the raw version and 26–29% after the adjustment.

![PCA map of reader-row vectors, raw and with length removed](../../results/embeddings/story_retellings/figures/05_embedding_pca_map_raw_and_length_removed.png)

### Limitations

Rows from the same story are not independent: a story with five readers contributes the same original text five times. Testing reader rows treats these correlated observations as separate, which makes the p-values smaller than they should be. The main effects are large enough that the conclusions would not change, but the p-values should not be read literally. A mixed-effects model with a random effect for story would give more honest p-values.

Length is only partly controlled. The notebook's length-matched bins (section 10) group rows by the average of the two retelling lengths, which does not make the two lengths equal: in the shortest quarter, human retellings average 38 words and GPT-4o 65. The human advantage holds in every quarter and grows with length (d = 0.78, 0.96, 1.19 and 1.49 with word2vec; 0.69 to 1.43 with GloVe). As a stricter check, in the 402 rows where the two retelling lengths are within 10% of each other, human retellings are still closer to the original (d = 1.36 for both models, closer in 92–93% of rows). The regression adjustment in figure 5 has the opposite problem. Originals are about four times longer than retellings, so removing length may also remove real differences between the sources.

The p-values are not corrected for multiple comparisons.

## DATA

The numbers behind these figures are in `results/embeddings/story_retellings/`, unless another folder is given:

- [`row_level_embedding_similarity_all_pairs.csv`](../../results/embeddings/story_retellings/row_level_embedding_similarity_all_pairs.csv): the three cosine scores for each reader row (figures 1–2)
- [`source_level_embedding_fidelity_summary_reader_rows.csv`](../../results/embeddings/story_retellings/source_level_embedding_fidelity_summary_reader_rows.csv): cosine means and paired tests, on all rows and by story tag (figures 1–2)
- [`source_level_embedding_drift_summary.csv`](../../results/embeddings/story_retellings/source_level_embedding_drift_summary.csv): drift distances, tests and drift angles (figure 3)
- [`source_level_embedding_distinguishability.csv`](../../results/embeddings/story_retellings/source_level_embedding_distinguishability.csv) and [`source_level_embedding_story_matching.csv`](../../results/embeddings/story_retellings/source_level_embedding_story_matching.csv): classifier accuracy and story matching (figure 4)
- [`source_level_embedding_pca_variance.csv`](../../results/embeddings/story_retellings/source_level_embedding_pca_variance.csv), [`source_level_embedding_pca_scree.csv`](../../results/embeddings/story_retellings/source_level_embedding_pca_scree.csv), [`source_level_embedding_source_separability.csv`](../../results/embeddings/story_retellings/source_level_embedding_source_separability.csv) and [`source_level_embedding_lda_centroids.csv`](../../results/embeddings/story_retellings/source_level_embedding_lda_centroids.csv): PCA variance, separability and human position, raw and with length removed (figure 5)
- [`source_level_embedding_pca_by_retell_length_quartile.csv`](../../results/embeddings/story_retellings/source_level_embedding_pca_by_retell_length_quartile.csv): the PCA checks within each retell-length quarter
- [`source_level_embedding_fidelity_length_matched.csv`](../../results/embeddings/story_retellings/source_level_embedding_fidelity_length_matched.csv): the fidelity test within each retell-length quarter and on rows with similar retelling lengths
- [`source_level_word_count_table.csv`](../../results/embeddings/story_retellings/source_level_word_count_table.csv): word counts per source
- [`word2vec/`](../../data/processed/features/embedding/story_retellings/word2vec/) and [`glove/`](../../data/processed/features/embedding/story_retellings/glove/): the vectors for each row (`row_level_retell_<source>_multi_embedding_vectors_<model>.csv`), in `data/processed/features/embedding/story_retellings/`
