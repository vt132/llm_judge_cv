from __future__ import annotations
from datetime import datetime
from pathlib import Path
import re
from openai import OpenAI
import os
import fitz
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional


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

def read_text_file(path: Path) -> str:
    return path.read_text(encoding='utf-8', errors='ignore')

def read_jd_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == '.pdf':
        return read_pdf(path)
    if ext in {'.md', '.markdown', '.txt'}:
        return read_text_file(path)
    raise ValueError(f"Unsupported JD file type: {path.name}")

file_path = Path("extract_template_jd.txt")

DEFAULT_JD_TEMPLATE = file_path.read_text(encoding="utf-8")
# print(DEFAULT_JD_TEMPLATE)
SYSTEM_PROMPT = (
    "You are an expert technical recruiter and hiring manager. "
    "Given a job description (JD) and a candidate jd/resume, you will evaluate the match. "
    "Be concise, objective, and back claims with evidence from the texts."
)

def build_jd_prompt( jd_text: str, template: str | None = None) -> str:
    tpl = template or DEFAULT_JD_TEMPLATE
    # Compute current month-year string, e.g., "October 2025"
    current_month_year = datetime.utcnow().strftime("%B %Y")
    # If user template explicitly has placeholder, substitute; else prepend a contextual line.
    if "{current_month_year}" not in tpl:
        tpl = (
            f"Current month-year: {current_month_year}. Use this to interpret timeline recency for YOE calculations.\n\n"
            + tpl + jd_text + "\n**IMPORTANT:** Return **ONLY the JSON**. Do **NOT** add any explanation, notes, or extra text. Fill the fields based on the jd."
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

load_dotenv()
API_KEY = os.getenv('OPENAI_API_KEY')
BASE_URL = os.getenv('OPENAI_BASE_URL', 'https://integrate.api.nvidia.com/v1')
MODEL_NAME = os.getenv('MODEL_NAME', 'nvidia/llama-3.3-nemotron-super-49b-v1')
if not API_KEY:
    raise SystemExit('OPENAI_API_KEY not set (configure in .env)')
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

def summarize_jd(jd_text):
    prompt = build_jd_prompt(jd_text, DEFAULT_JD_TEMPLATE)
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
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



def process_jd(jd_path: Path):
    try:
        text = read_jd_file(jd_path)
        result = summarize_jd(text)
        out_path = output_folder / (jd_path.stem + "_summary.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        return f"✅ Done {jd_path.name}"
    except Exception as e:
        return f"❌ Error {jd_path.name}: {e}"

# --- Chạy đa luồng ---
input_folder = Path("JD")
output_folder = Path("jd_summarized")
output_folder.mkdir(parents=True, exist_ok=True)

jd_files = []
jd_files.extend(input_folder.glob("*.pdf"))
jd_files.extend(input_folder.glob("*.md"))
jd_files.extend(input_folder.glob("*.markdown"))
jd_files.extend(input_folder.glob("*.txt"))
if not jd_files:
    print("No JD files found (pdf/md/markdown/txt).")

with ThreadPoolExecutor(max_workers=4) as executor:  # tùy máy, 4–8 luồng là hợp lý
    futures = [executor.submit(process_jd, p) for p in jd_files]
    for future in as_completed(futures):
        print(future.result())