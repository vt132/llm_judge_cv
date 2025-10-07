# CV-JD Evaluation Script

`eval_cv.py` evaluates summarized CVs against summarized JDs using an OpenAI-compatible endpoint (e.g. NVIDIA API) and produces a CSV of results. It now relies purely on environment variables / `.env` instead of CLI arguments.

## Prerequisites
1. Run `promt_cv.py` to generate summarized CV JSON files into `cv_summarized/`.
2. Run `promt_jd.py` to generate summarized JD JSON files into `jd_summarized/`.
3. Prepare `dataset_clean.csv` with at least columns: `cv_file_name,jd_file_name`.

## Environment Variables (.env)
Set these in `.env` (already created) or in your shell environment:

| Variable | Purpose | Default |
|----------|---------|---------|
| `OPENAI_API_KEY` | API key (required) | (none) |
| `OPENAI_BASE_URL` | API base URL | https://integrate.api.nvidia.com/v1 |
| `MODEL_NAME` | Model name | nvidia/llama-3.3-nemotron-super-49b-v1 |
| `EVAL_DATASET` | Input dataset CSV | dataset_clean.csv |
| `EVAL_OUTPUT` | Output CSV file | eval_results.csv |
| `CV_SUMMARY_DIR` | Directory of CV summaries | cv_summarized |
| `JD_SUMMARY_DIR` | Directory of JD summaries | jd_summarized |
| `EVAL_LIMIT` | Integer limit of pairs (blank = all) | (blank) |
| `EVAL_SKIP_EXISTING` | 1 = append new only | 0 |
| `EVAL_DRY_RUN` | 1 = list pairs only | 0 |

## Usage
1. Edit `.env` and fill `OPENAI_API_KEY`.
2. (Optional) Adjust other variables (e.g., `EVAL_DRY_RUN=1` for a listing).
3. Run:
```
python eval_cv.py
```

### Dry Run
Set `EVAL_DRY_RUN=1` in `.env` (or export it) and run the script to only list pairs.

### Limiting Pairs
Set `EVAL_LIMIT=20` to process only the first 20 pairs.

### Skipping Existing
If you already have a partially generated `eval_results.csv`, set `EVAL_SKIP_EXISTING=1` to append only new pairs.

## Output Columns
The output CSV includes original dataset columns plus:
- `llm_score_1_to_5`
- `verdict`
- `strengths` (JSON array as string)
- `gaps` (JSON array as string)

## Notes
- The script looks for `<stem>.json` or `<stem>_summary.json` in the respective summary folders.
- Missing summaries produce a placeholder verdict and empty strengths/gaps.
- Retries on API errors (3 attempts with exponential backoff).
- No command-line flags are needed; configuration is environment-driven.

## CV & JD Summarization Scripts Environment Setup
Both `prompt_cv.py` and `prompt_jd.py` now read credentials from `.env` using the same variable names:

```
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://integrate.api.nvidia.com/v1
MODEL_NAME=nvidia/llama-3.3-nemotron-super-49b-v1
```

Steps:
1. Copy `.env.example` to `.env` (if not already) and fill in `OPENAI_API_KEY`.
2. (Optional) change `MODEL_NAME` to another deployed / supported model.
3. Run `python prompt_cv.py` to populate `cv_summarized/`.
4. Run `python prompt_jd.py` to populate `jd_summarized/`.

Security: If any key was ever committed in history, rotate it immediately in your provider dashboard.
