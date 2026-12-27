# AI Resume Screener — Backend API

A stateless **FastAPI** REST API that parses PDF and DOCX resumes in memory, scores candidates against a selected job role or custom job description using weighted NLP metrics, runs a 4-layer authenticity check, groups batches into talent tiers with K-Means clustering, and exports Excel reports.

- **Live Frontend:** [https://ai-resume-screener-frontend-six.vercel.app](https://ai-resume-screener-frontend-six.vercel.app)
- **Live API (Hugging Face Spaces):** [https://altamash007-ai-resume-screener-backend.hf.space](https://altamash007-ai-resume-screener-backend.hf.space)
- **Interactive Docs:** [https://altamash007-ai-resume-screener-backend.hf.space/docs](https://altamash007-ai-resume-screener-backend.hf.space/docs)

---

## Key Features

- **Stateless In-Memory Processing:** Parses `.pdf` files with PyMuPDF byte streams and `.docx` files via `io.BytesIO`—no candidate files or personal data are written to disk or stored in a database.
- **5-Signal Weighted Scoring:** Combines exact + ontology skill match, interval-merged experience duration, semantic JD similarity, section formatting, and certification mentions using configurable `HIRING_STRATEGIES`.
- **One-Way Skill Ontology (`smart_match`):** Uses spaCy `PhraseMatcher` (`attr="LOWER"`) paired with `SKILL_ONTOLOGY` so concrete child skills satisfy parent requirements (e.g., `pytorch` satisfies `deep learning`) without falsely matching in reverse.
- **Semantic JD Similarity:** Encodes job requirements and resume text with Sentence-Transformers (`all-MiniLM-L6-v2`) and computes cosine similarity via `util.cos_sim`.
- **Interval-Merged Experience Parser:** Extracts date ranges inside the experience section, normalizes Unicode dashes, sorts intervals chronologically, and **merges overlapping periods** so concurrent jobs or internships are never double-counted.
- **4-Layer Authenticity Check:** Ordered early-exit checks for document validity, JD copy-paste (`> 95%` similarity), keyword stuffing (`> 15` occurrences using lookaround regex for symbol-ending skills like `c++` and `c#`), and AI-generated prose via `roberta-base-openai-detector`.
- **Batch K-Means Clustering (`k = 3`):** Groups candidates into **Top Talent**, **Average**, and **Below Cutoff** tiers using `[skill_score, Final Score]`, sorts cluster centroids by `sum(axis=1)` to prevent label switching, and labels only the top 5 candidates when batches exceed 15 resumes.
- **Head-to-Head Comparison:** Validates and compares two resumes side by side across all five metrics with Bar or Line charts (Base64 PNG).
- **Excel Report Export:** Generates downloadable `.xlsx` reports in memory using Pandas and `BytesIO`, with formula-injection sanitization via `_safe_excel_cell()`.

---

## Architecture & Request Flow

```text
Vercel Frontend (HTML / CSS / JS)
        │  REST (multipart/form-data or JSON)
        ▼
FastAPI Server (Startup Cache: spaCy + SBERT + RoBERTa, Agg Matplotlib)
        │
        ├─ GET  /              → Health check & cold-start wake-up
        ├─ POST /analyze       → Validate batch (max 30 files, 3 MB each)
        │                        ├─ In-memory PDF/DOCX text extraction
        │                        ├─ Contact info (Email, Phone, LinkedIn)
        │                        ├─ 5 scoring signals + 4-layer authenticity
        │                        ├─ Weighted score + experience/cutoff decision
        │                        ├─ Sort + K-Means plot (before scope filter)
        │                        └─ Excel (.xlsx) & PNG encoded as Base64 JSON
        ├─ POST /comparison    → Two-resume validation, scoring, Bar/Line PNG
        └─ POST /get_clusters  → Regenerates K-Means scatter plot (≥ 3 candidates)
```

---

## Scoring Strategies (`HIRING_STRATEGIES`)

Every strategy weights sum to **100**:

| Strategy | Skill | Experience | Format | JD Similarity | Certifications |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Balanced** | 30 | 30 | 15 | 15 | 10 |
| **Entry-Level** | 35 | 5 | 25 | 20 | 15 |
| **Medium-Level** | 40 | 35 | 10 | 10 | 5 |
| **Senior-Level** | 25 | 45 | 5 | 20 | 5 |

- Experience score scales linearly up to `100` at 5 years (`60` months).
- Certification score awards `20` points per matched issuer from the 17-entry `CERTIFICATES` list, capped at `100`.
- Formatting score measures presence of the 6 `EXPECTED_SECTIONS` (`education`, `experience`, `projects`, `skills`, `certifications`, `summary`).

---

## Supported Default Roles (22)

`AI/ML Engineer`, `GenAI Engineer`, `AI Product Analyst`, `Software Engineer`, `Data Analyst`, `DevOps Engineer`, `Frontend Developer`, `Backend Developer`, `Full Stack Developer`, `Data Engineer`, `Cloud Engineer`, `Cybersecurity Engineer`, `Mobile App Developer`, `Web Developer`, `UI/UX Designer`, `IOS Developer`, `Game Developer`, `QA / Test Engineer`, `Prompt Engineer`, `MLOps Engineer`, `Business Analyst`, `IT Support Engineer`

---

## API Endpoints

### `GET /`
Health check endpoint used by the frontend to wake up the Hugging Face container.
- **Response (`200 OK`):** `{"message": "Ai Resume Screener is Running ✅"}`

### `POST /analyze`
Batch-screens up to **30 resumes** (`.pdf` or `.docx`, max **3 MB** per file).

**Form Fields (`multipart/form-data`):**
| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `files` | `List[UploadFile]` | Required | Resume files (max 30, 3 MB each) |
| `hiring_strategy` | `str` | `"Balanced"` | `Balanced`, `Entry-Level`, `Medium-Level`, or `Senior-Level` |
| `input_mode` | `str` | `"Use Job Role"` | `"Use Job Role"` or `"Custom JD"` |
| `role` | `str` | `"AI/ML Engineer"` | Used when `input_mode` is `"Use Job Role"` |
| `jd_textbox` | `str` | `""` | Custom job description text |
| `experience_level` | `str` | `"0"` | Minimum experience threshold in **months** (`0` disables) |
| `cutoff_score` | `float` | `0.0` | Selection cutoff percentage |
| `report_scope` | `str` | `"All Resumes"` | `"All Resumes"` or `"Selected Resumes Only"` |

**Response (`200 OK`):**
Returns `results` (ranked list containing `Resume`, `Decision`, `Authenticity`, `Final Score`, `Email`, `Phone`, `LinkedIn`, `skill_score`, `experience_years`, `experience`, `jd_sim`, `fmt_score`, `cert_score`, `Matched`, `Missed`), `skipped`, `excel_base64`, and `cluster_chart`.

**Errors:**
- `400 Bad Request`: Exceeds 30 files, or no skills found/selected for screening.

### `POST /comparison`
Compares two validated resumes side by side.
- **Form Fields:** `file_a`, `file_b`, `role`, `input_mode`, `jd_textbox`, `chart_type` (`"Bar"` or `"Line"`).
- **Response (`200 OK`):** `resume_a`, `resume_b`, `scores_a`, `scores_b`, `chart_base64`, `matched_a`, `matched_b`.
- **Errors:** `400 Bad Request` if either document fails `is_valid_resume()` or no skills are defined.

### `POST /get_clusters`
Generates a Base64 K-Means scatter plot from an existing JSON array of candidate result dicts.
- **Errors:** `400 Bad Request` if fewer than 3 candidates are supplied.

---

## Tech Stack

- **Framework & Server:** FastAPI, Uvicorn
- **Document Parsing:** PyMuPDF (`pymupdf`), `python-docx`
- **NLP & Transformers:** spaCy (`en_core_web_sm`), Sentence-Transformers (`all-MiniLM-L6-v2`), Hugging Face `transformers` (`roberta-base-openai-detector`)
- **Data & ML:** Pandas, NumPy, scikit-learn (`KMeans`), `openpyxl`
- **Visualization:** Matplotlib (`Agg` headless backend)

---

## Local Setup

```bash
git clone [https://github.com/altamash8986/ai_screener_backend.git](https://github.com/altamash8986/ai_screener_backend.git)
cd ai_screener_backend

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install fastapi uvicorn python-multipart pymupdf python-docx spacy sentence-transformers transformers scikit-learn pandas numpy matplotlib openpyxl
python -m spacy download en_core_web_sm

uvicorn main:app --reload
```

The API runs at `http://127.0.0.1:8000` with interactive Swagger docs at `http://127.0.0.1:8000/docs`.

---

## Security & Engineering Safeguards

- **Batch & File-Size Limits:** Caps uploads at `30` resumes per batch and `3 MB` per file to guard container memory.
- **Excel Formula Sanitization:** `_safe_excel_cell()` prefixes untrusted strings starting with `=`, `+`, `-`, `@`, `\t`, or `\r` with `'` while preserving numeric columns and the `"---"` placeholder.
- **Authenticity Guardrails:** Invalid documents are blocked from receiving `"✅ Selected"`; raw cased text is passed to RoBERTa to preserve capitalization cues; unavailable detector states return `"ℹ️ AI Check Unavailable"` instead of false `"✅ Verified"` flags.
- **Clustering Reliability:** Runs K-Means on the full batch prior to `report_scope` filtering and guards against duplicate-score edge cases.
- **CORS Allowlist:** Configured for `http://localhost:3000`, `http://127.0.0.1:5500`, and `https://ai-resume-screener-frontend-six.vercel.app`.
- **Responsive Concurrency:** CPU-bound routes run as standard `def` endpoints in FastAPI's threadpool rather than blocking the async event loop.

---

## Known Limitations & Future Improvements

- **Scanned PDFs:** Image-only PDFs are not OCR-parsed; Tesseract/EasyOCR fallback is planned when extracted text is empty.
- **AI-Text Detector Scope:** `roberta-base-openai-detector` is trained on older GPT-2 prose, so AI flags are strictly advisory rather than automatic rejection triggers.
- **Custom JD Skill Coverage:** Custom JD skill extraction currently matches against the union of skills inside `GET_DEFAULT_ROLES`; expanding to a standalone skill taxonomy (e.g., ESCO/O*NET) will broaden coverage.
- **Synchronous CPU Execution:** Large hiring drives (100+ resumes) would benefit from asynchronous task queues (Redis + Celery), pre-signed object storage URLs instead of Base64 payloads, and optional PostgreSQL persistence.

---

## Author

**Mohd Altamash**  
GitHub: [@altamash8986](https://github.com/altamash8986) • Hugging Face: [@altamash007](https://huggingface.co/altamash007)
