from __future__ import annotations
"""CV summarization script.

Environment configuration:
    - Set OPENAI_API_KEY in a local .env file (see .env.example). DO NOT commit real keys.
    - Optionally set OPENAI_BASE_URL (defaults to NVIDIA integrate endpoint) and MODEL_NAME.

Security note: A hard-coded API key previously lived in this file. If this repository
was ever pushed publicly before removal, ROTATE that key immediately in the provider
dashboard and update your .env with a fresh key.
"""
from datetime import datetime
from pathlib import Path
import re
from openai import OpenAI
import os
import fitz
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- .env loader (simple) ---
def load_dotenv(dotenv_path: Path = Path('.env')):
    if not dotenv_path.exists():
        return
    for line in dotenv_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        k = k.strip(); v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)
def read_pdf(file_path):
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

file_path = Path("extract_template_cv.txt")

DEFAULT_USER_TEMPLATE = file_path.read_text(encoding="utf-8")
# print(DEFAULT_USER_TEMPLATE)
SYSTEM_PROMPT = (
    "You are an expert technical recruiter and hiring manager. "
    "Given a job description (JD) and a candidate CV/resume, you will evaluate the match. "
    "Be concise, objective, and back claims with evidence from the texts."
)

def build_user_prompt( cv_text: str, template: str | None = None) -> str:
    tpl = template or DEFAULT_USER_TEMPLATE
    # Compute current month-year string, e.g., "October 2025"
    current_month_year = datetime.utcnow().strftime("%B %Y")
    # If user template explicitly has placeholder, substitute; else prepend a contextual line.
    if "{current_month_year}" not in tpl:
        tpl = (
            f"Current month-year: {current_month_year}. Use this to interpret timeline recency for YOE calculations.\n\n"
            + tpl + cv_text + "**IMPORTANT:** Return **ONLY the JSON**. Do **NOT** add any explanation, notes, or extra text. Fill the fields based on the CV."
        )
    return tpl
    
def extract_json(text):
    try:
        # Tìm first {...} khớp JSON
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            json_text = match.group(0)
            return json.loads(json_text)
    except json.JSONDecodeError:
        pass
    return {"error": "Failed to parse JSON", "raw_text": text}

# --- Environment config (replaces hard-coded key) ---
load_dotenv()
API_KEY = os.getenv('OPENAI_API_KEY')
BASE_URL = os.getenv('OPENAI_BASE_URL', 'https://integrate.api.nvidia.com/v1')
MODEL_NAME = os.getenv('MODEL_NAME', 'nvidia/llama-3.3-nemotron-super-49b-v1')

if not API_KEY:
    raise SystemExit('OPENAI_API_KEY not set (create a .env with OPENAI_API_KEY=...)')

# --- OpenAI (NVIDIA) client instantiation ---
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

def summarize_cv(cv_text):
    prompt = build_user_prompt(cv_text, DEFAULT_USER_TEMPLATE)

    # print(prompt)

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
                {"role": "user", "content":prompt},
            ],
        temperature=0,
        top_p=1,
        max_tokens=16384,
        stream=True
    )

    full_output = ""
    for chunk in completion:
        reasoning = getattr(chunk.choices[0].delta, "reasoning_content", None)
        if reasoning:
            full_output += reasoning
        if chunk.choices[0].delta.content is not None:
            full_output += chunk.choices[0].delta.content

    return extract_json(full_output)


# input_folder = "cv_test"           # Folder chứa file PDF CV
# output_folder = "cv_summarized"        # Folder lưu JSON tóm tắt
# os.makedirs(output_folder, exist_ok=True)

# # --- Duyệt folder và tóm tắt CV ---
# for filename in os.listdir(input_folder):
#     if filename.lower().endswith(".pdf"):
#         cv_path = os.path.join(input_folder, filename)
#         cv_text = read_pdf(cv_path)
#         print(f"Processing {filename} ...")
#         cv_summary = summarize_cv(cv_text)

#         output_path = os.path.join(output_folder, filename.replace(".pdf", ".json"))
#         with open(output_path, "w", encoding="utf-8") as f:
#             json.dump(cv_summary, f, ensure_ascii=False, indent=2)

#         print(f"Saved summarized CV to {output_path}")


def process_cv(cv_path: Path):
    try:
        text = read_pdf(cv_path)
        result = summarize_cv(text)
        out_path = output_folder / (cv_path.stem + "_summary.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        return f"✅ Done {cv_path.name}"
    except Exception as e:
        return f"❌ Error {cv_path.name}: {e}"

# --- Chạy đa luồng ---
input_folder = Path("cv_full")
output_folder = Path("cv_summarized")
output_folder.mkdir(parents=True, exist_ok=True)

pdf_files = list(input_folder.glob("*.pdf"))

with ThreadPoolExecutor(max_workers=4) as executor:  # tùy máy, 4–8 luồng là hợp lý
    futures = [executor.submit(process_cv, pdf) for pdf in pdf_files]
    for future in as_completed(futures):
        print(future.result())