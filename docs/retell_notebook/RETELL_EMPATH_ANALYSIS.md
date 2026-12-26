# Empath Category Profiles Across Narrative Sources

## QUESTION

When human readers and GPT-4o retell the same stories, how do their Empath category profiles compare with the original stories and with each other? Which retelling stays closer to the original?

## SUMMARY

GPT-4o retellings use far more explicit emotion words than either the original stories or the human retellings. Examples are love (2.20% of words, against 0.41% in the originals and 0.44% in human retellings), joy, sadness, optimism and suffering. Human retellings instead use more words about the people and settings in the story, such as children, family, youth, friends, home and reading. Both retellings are about equally similar to the original in the overall shape of their Empath profiles (cosine 0.570 for human, 0.582 for GPT-4o). However, human retellings are closer in the size of the category percentages (L1 distance 0.257 against 0.278). The two retellings are less similar to each other (cosine 0.473) than either one is to the original. For the human versus GPT-4o comparison, 129 of 194 categories differ at uncorrected p \< .05. GPT-4o is higher in 80 of them and the human retelling in 49\.

## METHOD

DATA: The analysis uses 2,254 reader rows covering 668 unique stories: 1,150 rows (341 stories) tagged positive and 1,104 rows (327 stories) tagged negative. Each row pairs one original story with one reader's retelling of it and a GPT-4o retelling made for that row. Because a story can have several readers, its original text appears once for each of them, so every average below is weighted by readers. Texts were cleaned into a single paragraph. The originals average about 291 words, human retellings about 63 and GPT-4o retellings about 71\.

HOW EMPATH WORKS: Empath is a lexicon of 194 categories, each a list of words, such as *love*, *family* or *suffering*. For every text and category, the score is the number of words that match the category, divided by the total number of words and multiplied by 100\. A score of 2.0 therefore means 2% of the text's words fall in that category. The percentages are adjusted for length, but the retellings are much shorter than the originals. A short, compressed retelling can score higher than its source on many categories simply because it keeps the key words and drops the filler.

COMPARISONS: The bar chart and heatmap show each source's mean percentage per category. The heatmap splits these by story polarity. To measure how close a retelling is to its original, each text's 194 scores were treated as a vector and compared within each reader row:

- **Cosine similarity** measures whether the profiles have the same *shape*: 1 means the same relative mix of categories and 0 means no overlap.  
- **L1 distance** is the mean absolute difference per category, so it also measures *how large* the differences are: 0 means identical.

Human and GPT-4o scores were compared with a paired Wilcoxon signed-rank test and a paired t-test. For each category, the human and GPT-4o percentages in the same row were compared with a Wilcoxon signed-rank test. The effect size is the matched rank-biserial correlation, which runs from −1 (the human retelling is higher in every untied row) through 0 to \+1 (GPT-4o is higher in every untied row). The analysis is in `code/story_retellings/retell_empath_lexicon_analysis.ipynb`. The bar chart comes from step 7, the heatmap from step 8, the similarity plots from steps 11–11.6 and the diverging chart from steps 15–16.

## RESULT

### 1\. Category percentages by source

GPT-4o's largest increases are all emotion words. Compared with human retellings, GPT-4o is higher on love (+1.76 percentage points), sadness (+0.93), joy (+0.80), suffering (+0.75), optimism (+0.72), contentment (+0.67), zest (+0.61) and positive emotion (+0.61). In most of these categories the human retellings stay close to the originals. GPT-4o adds this emotional vocabulary itself rather than carrying it over from the source. Human retellings are higher on the concrete parts of the story: children (2.34 against 1.42 for GPT-4o), family (2.19 against 1.62), youth, friends, home and reading.

Empath's general *negative\_emotion* category goes the other way: human 1.35, original 1.14, GPT-4o 0.73. GPT-4o is still much higher on the more specific negative categories (sadness, suffering, fear), so it seems to use a different set of negative words, not fewer of them. Using a gap of more than 0.05 percentage points, 57 categories are higher in GPT-4o, 34 are higher in human retellings and 103 are about the same.

![Empath category percentages for original, human and GPT-4o texts](../../results/empath/story_retellings/figures/01_empath_category_percentages_original_human_gpt.png)

### 2\. Category percentages by story polarity

GPT-4o matches its emotional vocabulary to the story's polarity, and it does so strongly. In positive stories its highest categories are love (2.67, against 0.53 in the originals and 0.57 in human retellings), positive emotion (2.36) and optimism (2.07). In negative stories they are sadness (2.04, against 0.35 and 0.56) and suffering (2.00, against 0.47 and 0.66). GPT-4o also keeps a high love score in negative stories (1.70, against 0.28 in the originals). In human retellings the highest cells are again about people: in negative stories, family (2.69) and children (2.67) are the two highest cells in the whole heatmap. Across both polarities, the human column looks like a stronger version of the original column, while the GPT-4o column has a different pattern of its own.

![Empath category percentage heatmap by story polarity](../../results/empath/story_retellings/figures/02_empath_category_percentage_heatmap_by_story_polarity.png)

### 3\. Similarity to the original: cosine and L1 distance

The two measures give slightly different answers. On cosine similarity the two retellings are effectively tied. The GPT-4o mean is slightly higher, but the effect is negligible (d \= −0.06), the Wilcoxon test is not significant (p \= .55), and only the t-test reaches significance (p \= .006). On L1 distance, human retellings are reliably closer to the original (0.257 against 0.278; d \= −0.19; Wilcoxon p \< 10⁻²³). The human retelling has the smaller distance in 59% of rows. Put together, both retellings keep roughly the same mix of categories as the original, but GPT-4o pushes the category percentages further away, mainly by adding emotion words.

The two retellings are more different from each other than either is from the original (cosine 0.473, L1 0.330). The spread is wide for every comparison: cosine scores for single rows run from about 0 to 1\. This is expected for 60–70-word texts in which most of the 194 categories score zero.

![Cosine similarity and L1 distance between narrative sources](../../results/empath/story_retellings/figures/03_empath_cosine_similarity_and_l1_distance.png)

| Measure | Human vs Original | GPT-4o vs Original | Human vs GPT-4o | Human vs GPT-4o test (closeness to original) |
| :---- | ----: | ----: | ----: | :---- |
| Cosine similarity, mean (median) | 0.570 (0.597) | 0.582 (0.592) | 0.473 (0.487) | d \= −0.06; Wilcoxon p \= .55; t-test p \= .006 |
| L1 distance, mean (median) | 0.257 (0.246) | 0.278 (0.267) | 0.330 (0.320) | d \= −0.19; Wilcoxon p \< 10⁻²³ |

### 4\. Human vs GPT-4o retelling for each category (diverging bar chart)

Of the 194 categories, 129 differ between human and GPT-4o retellings at uncorrected p \< .05, and 94 still do after a Bonferroni correction (p \< .05/194). GPT-4o is higher in 80 of the 129 and the human retelling in 49\. The effects are often large: 49 categories have \|r\| ≥ 0.5. On the GPT-4o side the largest effects are love (r \= 0.90), joy (0.89), gain (0.86), zest (0.84), pride (0.83), surprise (0.83) and sadness (0.78). On the human side they are swearing terms (r \= −0.94), feminine (−0.85), writing (−0.84), youth (−0.69), pet (−0.56), hearing (−0.55) and phone (−0.55). Human retellings therefore keep more of the informal, concrete detail in the stories (people, objects, swearing), while GPT-4o turns stories into named emotions. Some extreme values come from very rare categories. For example, *monster* (r \= 0.95) has mean percentages of only 0.002 and 0.014, so these should be read alongside the category means. Bars for categories with p ≥ .05 are drawn at 0\.

![Matched rank-biserial correlation, human vs GPT-4o retelling, for every Empath category](../../results/empath/story_retellings/figures/04_empath_matched_rank_biserial_human_retell_vs_gpt_retell.png)

### Limitations

The original story's scores are repeated for every reader of that story, and the tests treat reader rows as independent. The p-values therefore do not account for clustering within stories and are probably too small. The category tests are not corrected for multiple comparisons, except where Bonferroni is mentioned above. Empath counts single words without context, so negation ("not happy") and words with several meanings are scored the same as any other match. The retellings are short and the originals long, so differences between retellings and originals partly reflect compression as well as changes in content.

## DATA

The numbers behind these figures are in `results/empath/story_retellings/`:

- [`source_level_empath_category_distributions.csv`](../../results/empath/story_retellings/source_level_empath_category_distributions.csv): category means per source and the GPT-minus-human gap (figures 1–2)
- [`source_level_empath_fidelity_summary_reader_rows.csv`](../../results/empath/story_retellings/source_level_empath_fidelity_summary_reader_rows.csv): cosine and L1 tests (figure 3)
- [`row_level_similarity_all_pairs_with_vectors.csv`](../../results/empath/story_retellings/row_level_similarity_all_pairs_with_vectors.csv): Empath vectors and cosine and L1 scores for each row, for all three pairs
- [`source_level_empath_friedman_wilcoxon_three_pairs_all_reader_rows.csv`](../../results/empath/story_retellings/source_level_empath_friedman_wilcoxon_three_pairs_all_reader_rows.csv): Wilcoxon, Friedman and rank-biserial results for each category (figure 4)
- [`source_level_pairwise_comparison_categires.csv`](../../results/empath/story_retellings/source_level_pairwise_comparison_categires.csv): paired t-tests and Cohen's d for each category and source pair
- [`source_level_empath_valence_profiles.csv`](../../results/empath/story_retellings/source_level_empath_valence_profiles.csv): mean valence (positive and negative) by source and story tag
- [`source_level_empath_valence_arousal_profiles.csv`](../../results/empath/story_retellings/source_level_empath_valence_arousal_profiles.csv): mean valence/arousal quadrant by source and story tag

Earlier versions of the Empath figures are in [`_old/`](http://_old/).