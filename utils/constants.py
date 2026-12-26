from pathlib import Path

PROJECT_ROOT = next(
    directory for directory in (Path.cwd(), *Path.cwd().parents)
    if (directory/'data'/'raw'/'part2_df_out_raw_08-06.xlsx').is_file()
)

RESULTS_DIR = PROJECT_ROOT / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_DIR = PROJECT_ROOT / 'data' / 'processed' / 'features'
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_DIR = PROJECT_ROOT / 'data' / 'clean' / 'story_retellings'
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_ORIGINAL_STORY_DATA = CLEAN_DIR / 'clean_original_story_data.csv'
CLEAN_HUMAN_RETELL_DATA = CLEAN_DIR / 'clean_human_retell_data.csv'
CLEAN_GPT_RETELL_DATA = CLEAN_DIR / 'clean_gpt_retell_data.csv'

CLEAN_RESPONSES_DIR = PROJECT_ROOT / 'data' / 'clean' / 'responses'
CLEAN_RESPONSES_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_RESPONSE_DATA = CLEAN_RESPONSES_DIR / 'filtered_responses.csv'
