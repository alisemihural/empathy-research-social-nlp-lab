# Story Retellings: GoEmotions

Contents of `code/story_retellings/retell_goemotions.ipynb`. Each numbered step matches the header comment at the top of the corresponding code cell.

## 1. Set the working directory

Searches upward from the notebook's location for the folder that contains `data/raw/part2_df_out_raw_08-06.xlsx`, treats it as the project root, and makes it the working directory, so file paths work wherever the notebook is opened from.

## 2. Imports and output folders

Loads the libraries for data handling and plotting, sets pandas and seaborn display options, and creates the two output folders: `data/processed/features/goemotions/story_retellings/` for the per-text emotion scores and `data/processed/comparisons/goemotions/story_retellings/` for the summary tables. Empath and the scipy/statsmodels tests are imported but not used in this notebook.

## 3. Load and filter the data

Reads the raw Excel file and keeps the story ID, the positive/negative tag, the human and GPT empathy scores, the original story, the human retelling and the GPT-4o retelling, renaming them to clearer column names. Scores are converted to numbers, only stories tagged 'pos' or 'neg' are kept, and rows missing a score or any text are dropped. Each remaining row is one reader's response to one story, so every story appears once per reader.

## 4. Score emotions and compare sources

Builds one list of texts from three sources: the original stories (one per story), the human retellings and the GPT retellings (one per reader per story). Each text is scored with the GoEmotions classifier `SamLowe/roberta-base-go_emotions`, which gives a 0-1 score for each of 28 emotions (including neutral); texts longer than 256 tokens are cut off. Each text's highest-scoring emotion becomes its assigned emotion. The cell then counts what share of each source's texts got each emotion, compares the shares (human minus original, GPT minus original, GPT minus human), draws a heatmap of the shares, and checks that each source's shares add up to 1. It saves `retell_goemotions_scores.csv` (every text with all 28 scores) to the features folder, and `retell_goemotions_assignment_details.csv`, `retell_goemotions_summary.csv` and `retell_goemotions_comparison.csv` to the comparisons folder.
