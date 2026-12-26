# Project Summary

Empathy study (Social NLP Lab): how human vs. GPT story retellings and responses differ from the original stories in empathy, emotion, topic, and semantic content.

## Layout

| Path | Contents |
| :---- | :---- |
| `data/raw/` | `part2_df_out_raw_08-06.xlsx` (source dataset), `lexicons/` (WWBP empathy/distress) |
| `data/clean/` | Cleaned intermediate data (empty for now) |
| `data/processed/features/` | Per-text method output, one row per text, no comparisons (Empath, LIWC-22, GoEmotions, BERTopic, embedding) |
| `results/story_retellings/(csv and figures)` | Human vs. GPT vs. original statistics (tests, effect sizes, summaries), by method |
| `results/responses/(csv and figures)` | Human vs. GPT vs. original statistics (tests, effect sizes, summaries), by method |
| `code/story_retellings/` | Retelling analyses: BERTopic, GoEmotions, LIWC, Empath/WWBP, multi-embedding |
| `code/responses/` | Response analyses: BERTopic, GoEmotions, multi-embedding |
| `docs/` | Bibliography, agendas, method write-ups (`methods/`), model cards, results explenations |
| `presentation/overleaf/` | Overleaf paper project (paper, lit review, RQ figures and reports) |

Notebooks locate the project root by searching upward for data/raw/part2\_df\_out\_raw\_08-06.xlsx, so they run from any working directory.