"""Evaluate CV vs JD pairs listed in dataset_clean.csv using an OpenAI-compatible client.

Sources:
  - Summarized CV JSON files located in ./cv_summarized (e.g. <cv_file_name>.json or <cv_file_name>_summary.json)
  - Summarized JD JSON files located in ./jd_summarized (e.g. <jd_file_name>.json or <jd_file_name>_summary.json)
  - Pairing information in dataset_clean.csv (columns: cv_file_name, jd_file_name, ...)

Output:
  - A new CSV (default: eval_results.csv) containing the original pairing columns plus:
	  llm_score_1_to_5, verdict, strengths, gaps

Configuration:
  - API key via env var: OPENAI_API_KEY (or pass --api-key)
  - Base URL via env var: OPENAI_BASE_URL (or pass --base-url) (default: https://integrate.api.nvidia.com/v1)
  - Model via env var: MODEL_NAME (or pass --model) (default: nvidia/llama-3.3-nemotron-super-49b-v1)

Example:
  python eval_cv.py --dataset dataset_clean.csv --out eval_results.csv \
	  --base-url https://integrate.api.nvidia.com/v1 --model nvidia/llama-3.3-nemotron-super-49b-v1

Dry run (no API calls):
  python eval_cv.py --dry-run

NOTE: This script expects the summarized JSONs to already exist. Use promt_cv.py and promt_jd.py beforehand.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, List
import time
import threading
from typing import Tuple

# Simple .env loader (no external dependency) ---------------------------------
def load_dotenv(dotenv_path: Path = Path('.env')) -> None:
	"""Load key=value pairs from a .env file into os.environ if not already set.
	Lines beginning with # are ignored. Does not overwrite existing env vars.
	"""
	if not dotenv_path.exists():
		return
	for line in dotenv_path.read_text(encoding='utf-8').splitlines():
		line = line.strip()
		if not line or line.startswith('#'):
			continue
		if '=' not in line:
			continue
		key, value = line.split('=', 1)
		key = key.strip()
		value = value.strip().strip('"').strip("'")
		os.environ.setdefault(key, value)

try:
	from openai import OpenAI
except ImportError as e:  # Provide guidance
	raise SystemExit("Missing openai package. Install with: pip install openai") from e


@dataclass
class PairInput:
	cv_file: str
	jd_file: str
	raw_row: Dict[str, Any]


def load_json_with_variants(folder: Path, stem: str) -> Optional[Dict[str, Any]]:
    """Load summary JSON strictly following the pattern <stem>_summary.json.
    Returns dict or None if missing or invalid.
    """
    path = folder / f"{stem}_summary.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"error": f"Invalid JSON in {path.name}"}


def build_messages(cv_summary: Dict[str, Any], jd_summary: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build chat messages by loading template file and substituting placeholders.
    Placeholders: <<CV_JSON>>, <<JD_JSON>>.
    """
    system_note = (
        "SYSTEM NOTE:\n"
        "- You will be given two JSON objects: `cv_json` (from Step 1) and `jd_json` (from Step 1). Both strictly follow the extraction schemas.\n"
        "- Return ONLY a single JSON object exactly matching the schema below. Do NOT include chain-of-thought or extra text."
    )
    template_path = Path("evaluation_user_prompt.txt")
    if not template_path.exists():
        raise FileNotFoundError("Missing evaluation_user_prompt.txt template file")
    raw_template = template_path.read_text(encoding="utf-8")
    user_prompt = raw_template.replace("<<CV_JSON>>", json.dumps(cv_summary, ensure_ascii=False, indent=2)) \
                              .replace("<<JD_JSON>>", json.dumps(jd_summary, ensure_ascii=False, indent=2))
    return [
        {"role": "system", "content": system_note},
        {"role": "user", "content": user_prompt},
    ]


def call_llm(client: OpenAI, model: str, messages: List[Dict[str, str]], max_retries: int = 3, backoff: float = 2.0) -> Dict[str, Any]:
	"""Call LLM and parse the first JSON object in its response.

	If EVAL_STREAM=1 is set, uses streaming aggregation; otherwise uses a simple
	non-stream call (default). Fixes prior bug where code iterated over a
	non-streaming response object.

	Returns a dict. On success the parsed JSON object is returned (must be an
	object) with an added key '_raw' that contains the full original text output
	from the model. On failure the dict will contain keys:
	  - error: error description
	  - _raw: raw text captured (may be empty string if no output)
	"""
	stream = os.getenv("EVAL_STREAM", "0") == "1"
	permissive = os.getenv("EVAL_PERMISSIVE_JSON", "1") == "1"  # default on for robustness
	last_error = None

	def _try_standard_parse(text: str):
		start = text.find('{')
		end = text.rfind('}')
		if start != -1 and end != -1 and end > start:
			json_text = text[start:end+1]
			parsed = json.loads(json_text)
			if not isinstance(parsed, dict):
				return {"error": "Top-level JSON is not an object", "_raw": text}
			parsed.setdefault('_raw', text)
			return parsed
		return None

	def _sanitize_loose_json(text: str) -> str:
		"""Attempt heuristic fixes for common JSON mistakes from LLMs:
		- single quotes -> double quotes (only for keys/values)
		- unquoted keys: foo: -> "foo":
		- trailing commas before } or ]
		"""
		import re
		body = text
		# extract object region first to avoid damaging surrounding commentary
		start = body.find('{')
		end = body.rfind('}')
		if start == -1 or end == -1 or end <= start:
			return body
		obj = body[start:end+1]
		# Replace Windows smart quotes
		obj = obj.replace('“', '"').replace('”', '"').replace('’', "'")
		# Convert single-quoted strings to double quotes cautiously
		# pattern: '...'
		obj = re.sub(r"'([^'\\]*(?:\\.[^'\\]*)*)'", lambda m: '"' + m.group(1).replace('"', '\\"') + '"', obj)
		# Quote unquoted keys (before colon) not already quoted
		obj = re.sub(r'(?m)(^|[,{\s])(\s*)([A-Za-z_][A-Za-z0-9_\-]*)\s*:', lambda m: f"{m.group(1)}{m.group(2)}\"{m.group(3)}\":", obj)
		# Remove trailing commas
		obj = re.sub(r',\s*([}\]])', r'\1', obj)
		return obj

	def _try_permissive_parse(text: str):
		try:
			fixed = _sanitize_loose_json(text)
			parsed = json.loads(fixed)
			if isinstance(parsed, dict):
				parsed.setdefault('_raw', text)
				parsed['_parsed_via'] = 'permissive'
				return parsed
			return {"error": "Permissive parse produced non-object", "_raw": text}
		except Exception as e:  # noqa: BLE001
			return {"error": f"Permissive parse failed: {e}", "_raw": text}

	for attempt in range(1, max_retries + 1):
		try:
			completion = client.chat.completions.create(
				model=model,
				messages=messages,
				temperature=0.1,
				top_p=1,
				max_tokens=32768,
				stream=stream,
			)
			if stream:
				full_output = ""
				for chunk in completion:  # streaming generator
					try:
						reasoning = getattr(chunk.choices[0].delta, "reasoning_content", None)
						if reasoning:
							full_output += reasoning
						delta_content = getattr(chunk.choices[0].delta, "content", None)
						if delta_content:
							full_output += delta_content
					except Exception:
						continue
			else:
				choice = completion.choices[0]
				message_obj = getattr(choice, "message", None)
				content = None
				if message_obj is not None:
					content = getattr(message_obj, "content", None)
					if content is None and isinstance(message_obj, dict):
						content = message_obj.get("content")
				if content is None:
					content = getattr(choice, "content", "")
				reasoning_attr = None
				if message_obj is not None:
					reasoning_attr = getattr(message_obj, "reasoning_content", None)
				full_output = (reasoning_attr or "") + (content or "")

			# Primary strict parse
			parsed_primary = None
			try:
				parsed_primary = _try_standard_parse(full_output)
			except json.JSONDecodeError as je:
				last_error = je
			if isinstance(parsed_primary, dict) and 'error' not in parsed_primary:
				return parsed_primary
			# If primary failed and permissive enabled, attempt fallback
			if permissive:
				fallback = _try_permissive_parse(full_output)
				if 'error' not in fallback:
					return fallback
				last_error = fallback.get('error')
			else:
				if parsed_primary is None:
					last_error = last_error or ValueError("No JSON object found in model output")
		except Exception as e:
			last_error = e
		if attempt < max_retries:
			time.sleep(backoff * attempt)
	return {"error": f"LLM call failed after {max_retries} attempts: {last_error}", "_raw": ""}


def parse_dataset(dataset_path: Path) -> List[PairInput]:
	rows = []
	with dataset_path.open("r", encoding="utf-8", newline="") as f:
		reader = csv.DictReader(f)
		required_cols = {"cv_file_name", "jd_file_name"}
		missing = required_cols - set(reader.fieldnames or [])
		if missing:
			raise ValueError(f"dataset missing required columns: {missing}")
		for row in reader:
			cv_stem = Path(row["cv_file_name"]).stem
			jd_stem = Path(row["jd_file_name"]).stem
			rows.append(PairInput(cv_file=cv_stem, jd_file=jd_stem, raw_row=row))
	return rows


def get_config() -> Tuple[Path, Path, Path, str, Optional[str], str, str, bool, Optional[int], bool, int]:
	"""Gather configuration from environment (after .env load).

	Returns tuple:
	(dataset_path, cv_dir, jd_dir, out_file, api_key, base_url, model,
	 dry_run, limit, skip_existing, workers)
	"""
	dataset = os.getenv("EVAL_DATASET", "dataset_clean.csv")
	cv_dir = os.getenv("CV_SUMMARY_DIR", "cv_summarized")
	jd_dir = os.getenv("JD_SUMMARY_DIR", "jd_summarized")
	out_file = os.getenv("EVAL_OUTPUT", "eval_results.csv")
	api_key = os.getenv("OPENAI_API_KEY")
	base_url = os.getenv("OPENAI_BASE_URL", "https://integrate.api.nvidia.com/v1")
	model = os.getenv("MODEL_NAME", "nvidia/llama-3.3-nemotron-super-49b-v1")
	dry_run = os.getenv("EVAL_DRY_RUN", "0") == "1"
	limit_raw = os.getenv("EVAL_LIMIT", "").strip()
	limit = int(limit_raw) if limit_raw.isdigit() else None
	skip_existing = os.getenv("EVAL_SKIP_EXISTING", "0") == "1"
	workers = int(os.getenv("EVAL_WORKERS", "4"))
	return (
		Path(dataset), Path(cv_dir), Path(jd_dir), out_file, api_key, base_url, model, dry_run, limit, skip_existing, workers
	)


class RateLimiter:
	"""Simple rate limiter enforcing max requests per minute (RPM)."""
	def __init__(self, rpm: int):
		self.min_interval = 60.0 / rpm if rpm > 0 else 0
		self._lock = threading.Lock()
		self._last_time = 0.0

	def wait(self):
		if self.min_interval <= 0:
			return
		with self._lock:
			now = time.time()
			elapsed = now - self._last_time
			wait_for = self.min_interval - elapsed
			if wait_for > 0:
				time.sleep(wait_for)
			self._last_time = time.time()


def main():
	load_dotenv()  # Load .env if present
	# --- Timing start ---
	start_time = time.perf_counter()
	# We'll fill these later even if early return (e.g., dry-run)
	processed_for_timing = 0
	(
		dataset_path,
		cv_dir,
		jd_dir,
		out_filename,
		api_key,
		base_url,
		model,
		dry_run,
		limit,
		skip_existing,
		workers,
	) = get_config()

	# Rate limit settings
	max_rpm = int(os.getenv("EVAL_MAX_RPM", "40"))  # default 40 rpm per user requirement
	limiter = RateLimiter(max_rpm)

	# Raw response persistence settings
	save_raw = os.getenv("EVAL_SAVE_RAW", "0") == "1"
	raw_dir = Path(os.getenv("EVAL_RAW_DIR", "eval_raw"))
	if save_raw:
		raw_dir.mkdir(parents=True, exist_ok=True)

	# Optional caching
	cache_file = Path(os.getenv("EVAL_CACHE_FILE", "eval_cache.json"))
	if cache_file.exists():
		try:
			cache: Dict[str, Any] = json.loads(cache_file.read_text(encoding="utf-8"))
		except Exception:
			cache = {}
	else:
		cache = {}
	cache_changed = False

	# Only enforce API key when not in dry-run mode
	if not dry_run and not api_key:
		raise SystemExit("API key is required. Set OPENAI_API_KEY in environment or .env file (or set EVAL_DRY_RUN=1).")

	if not dataset_path.exists():
		raise SystemExit(f"Dataset not found: {dataset_path}")
	if not cv_dir.exists() or not jd_dir.exists():
		raise SystemExit("cv-dir or jd-dir does not exist. Generate summaries first.")

	pairs = parse_dataset(dataset_path)
	if limit:
		pairs = pairs[:limit]

	if dry_run:
		print(f"Found {len(pairs)} pairs (showing up to {limit or len(pairs)}):")
		for p in pairs:
			print(f" - CV: {p.cv_file} -> JD: {p.jd_file}")
		# Dry run timing summary
		elapsed = time.perf_counter() - start_time
		print(f"Timing Summary: elapsed {elapsed:.2f}s (dry-run) | pairs listed: {len(pairs)}")
		return

	# Prepare output writing; resume support if skip-existing
	output_path = Path(out_filename)
	existing_keys = set()
	write_header = True
	if output_path.exists():
		if skip_existing:
			with output_path.open("r", encoding="utf-8", newline="") as f_in:
				r = csv.DictReader(f_in)
				for row in r:
					key = (row.get("cv_file_name"), row.get("jd_file_name"))
					existing_keys.add(key)
			write_header = False  # Keep existing
		else:
			# Overwrite file
			pass

	fieldnames = [
		"cv_file_name",
		"jd_file_name",
		# Preserve any original dataset columns if you want: load first row to infer
		# We'll unify by including all raw columns except those we add later to avoid duplication
	]

	# Determine all original columns to preserve ordering (excluding duplicates)
	with dataset_path.open("r", encoding="utf-8", newline="") as f_in:
		r = csv.DictReader(f_in)
		orig_cols = [c for c in r.fieldnames if c not in fieldnames]
	fieldnames.extend(orig_cols)
	# Append evaluation columns
	eval_cols = ["llm_score_1_to_5", "verdict", "strengths", "gaps"]
	fieldnames.extend([c for c in eval_cols if c not in fieldnames])

	client = OpenAI(base_url=base_url, api_key=api_key)

	def cache_key(cv_id: str, jd_id: str, model_name: str) -> str:
		return f"{cv_id}|||{jd_id}|||{model_name}"

	processed = 0
	lock_io = threading.Lock()
	lock_cache = threading.Lock()
	mode = "a" if (output_path.exists() and skip_existing) else "w"
	f_out = output_path.open(mode, encoding="utf-8", newline="")
	writer = csv.DictWriter(f_out, fieldnames=fieldnames)
	if write_header:
		writer.writeheader()

	def evaluate_pair(pair: PairInput):
		key_local = (pair.cv_file, pair.jd_file)
		if key_local in existing_keys:
			return None
		cv_json = load_json_with_variants(cv_dir, pair.cv_file)
		jd_json = load_json_with_variants(jd_dir, pair.jd_file)
		if cv_json is None or jd_json is None:
			result_local = {
				"llm_score_1_to_5": "",
				"verdict": "Missing summary (CV or JD)",
				"strengths": "[]",
				"gaps": "[]",
			}
		else:
			ckey = cache_key(pair.cv_file, pair.jd_file, model)
			with lock_cache:
				eval_json = cache.get(ckey)
			if eval_json is None:
				messages = build_messages(cv_json, jd_json)
				limiter.wait()
				eval_json = call_llm(client, model, messages)
				print({k: v for k, v in eval_json.items() if k != '_raw'})  # avoid flooding stdout
				with lock_cache:
					cache[ckey] = eval_json
					nonlocal cache_changed
					cache_changed = True
			# Save raw response if requested
			if isinstance(eval_json, dict) and '_raw' in eval_json and save_raw:
				try:
					fname = f"{pair.cv_file}___{pair.jd_file}___{model.replace('/', '_')}.txt"
					raw_path = raw_dir / fname
					# Only write if not already present (idempotent across retries / cache loads)
					if not raw_path.exists():
						raw_path.write_text(eval_json.get('_raw', ''), encoding='utf-8')
				except Exception as e:
					print(f"Warning: failed to write raw response file for {pair.cv_file} vs {pair.jd_file}: {e}")
			if "error" in eval_json:
				result_local = {
					"llm_score_1_to_5": "",
					"verdict": f"ERROR: {eval_json['error']}",
					"strengths": "[]",
					"gaps": "[]",
				}
			else:
				strengths = eval_json.get("strengths")
				gaps = eval_json.get("gaps")
				if isinstance(strengths, list):
					strengths_str = json.dumps(strengths, ensure_ascii=False)
				else:
					strengths_str = json.dumps([strengths] if strengths else [], ensure_ascii=False)
				if isinstance(gaps, list):
					gaps_str = json.dumps(gaps, ensure_ascii=False)
				else:
					gaps_str = json.dumps([gaps] if gaps else [], ensure_ascii=False)
				result_local = {
					"llm_score_1_to_5": eval_json.get("score_1_to_5", ""),
					"verdict": eval_json.get("verdict", ""),
					"strengths": strengths_str,
					"gaps": gaps_str,
				}
		out_row = {**pair.raw_row, **result_local}
		out_row["cv_file_name"] = pair.raw_row.get("cv_file_name", pair.cv_file)
		out_row["jd_file_name"] = pair.raw_row.get("jd_file_name", pair.jd_file)
		with lock_io:
			nonlocal processed
			writer.writerow(out_row)
			processed += 1
			print(f"Processed {processed}/{len(pairs)}: {pair.cv_file} vs {pair.jd_file}")
		return True

	from concurrent.futures import ThreadPoolExecutor, as_completed
	with ThreadPoolExecutor(max_workers=workers) as executor:
		futures = [executor.submit(evaluate_pair, p) for p in pairs]
		for fut in as_completed(futures):  # consume to surface exceptions
			_ = fut.result()

	f_out.close()
	print(f"Done. Wrote {processed} evaluations to {output_path}")
	if cache_changed:
		try:
			cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
			print(f"Cache persisted to {cache_file} ({len(cache)} entries)")
		except Exception as e:
			print(f"Warning: failed to write cache file {cache_file}: {e}")

	# Optional metrics computation -------------------------------------------------
	if os.getenv("EVAL_COMPUTE_METRICS", "0") == "1":
		metrics_file = Path(os.getenv("EVAL_METRICS_FILE", "metrics.json"))
		gt_scores: List[float] = []
		pred_scores: List[float] = []
		pass_total = 0
		pass_correct = 0
		row_count = 0
		try:
			with output_path.open("r", encoding="utf-8", newline="") as f_res:
				reader = csv.DictReader(f_res)
				for row in reader:
					row_count += 1
					gt_raw = row.get("score")  # ground truth column name assumed 'score'
					pred_raw = row.get("llm_score_1_to_5")
					try:
						gt = float(gt_raw) if gt_raw not in (None, "", "NA") else None
						pred = float(pred_raw) if pred_raw not in (None, "", "NA") else None
					except ValueError:
						gt = None
						pred = None
					if gt is not None and pred is not None:
						gt_scores.append(gt)
						pred_scores.append(pred)
						# Pass/Fail mapping: pass if >=4
						gt_pass = gt >= 4
						pred_pass = pred >= 4
						pass_total += 1
						if gt_pass == pred_pass:
							pass_correct += 1
				mae = sum(abs(g - p) for g, p in zip(gt_scores, pred_scores)) / len(gt_scores) if gt_scores else None
				pass_acc = (pass_correct / pass_total) if pass_total else None
				metrics = {
					"pairs_evaluated": processed,
					"rows_with_scores": len(gt_scores),
					"mae_score": round(mae, 4) if mae is not None else None,
					"pass_fail_accuracy": round(pass_acc, 4) if pass_acc is not None else None,
					"pass_threshold": 4,
					"definition": {
						"mae": "Mean absolute error between ground truth 'score' and model 'llm_score_1_to_5'",
						"pass_fail_accuracy": "Accuracy comparing (gt>=4) vs (pred>=4)"
					},
				}
				metrics_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
				print("Metrics Summary:")
				print(json.dumps(metrics, indent=2, ensure_ascii=False))
		except Exception as e:
			print(f"Warning: failed to compute metrics: {e}")

	# --- Timing end & summary ---
	end_time = time.perf_counter()
	elapsed = end_time - start_time
	pairs_count = len(pairs)
	processed_for_timing = processed  # ensure name clarity
	avg_sec_per_pair = (elapsed / processed_for_timing) if processed_for_timing else 0.0
	effective_rpm = (processed_for_timing / elapsed * 60.0) if elapsed > 0 else 0.0
	print("Timing Summary:")
	print(
		f"  Total elapsed: {elapsed:.2f}s ({elapsed/60:.2f} min) | Pairs processed: {processed_for_timing}/{pairs_count}"
	)
	print(
		f"  Avg latency per pair: {avg_sec_per_pair:.2f}s | Effective throughput: {effective_rpm:.2f} RPM (requests/min)"
	)
	print(f"  Configured max RPM: {max_rpm} | Workers: {workers}")


if __name__ == "__main__":
	main()

