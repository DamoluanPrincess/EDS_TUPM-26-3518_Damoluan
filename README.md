# AIP-01 · Inference Latency Spikes — Engineering Data Analytics Web Application

**Topic ID:** AIP-01 (Pillar 8: AI Model Performance Metrics · Concept 01)
**Course:** Computer Programming 1 · TUP Manila · Final Project
**Title:** Inference Latency Variation Across Input Size and Models in LLM Serving Benchmarks

A Flask application (extended from Laboratory Activity 10) with animated Sign In / Sign Up / Sign Out pages and a
login-protected research dashboard: cleaned-data preview, statistics, 4 static graphs and 2 playable animations.

## Dataset
| Item | Value |
|---|---|
| Source | https://huggingface.co/datasets/rbgo/llm-inference-benchmark (file `LLM-inference-benchmark-3.csv`) |
| License | Not stated on the dataset page. Confirm with the instructor before redistributing the CSV. |
| Variables | Token_Count, TTFT (s), Latency (s), Tokens-per-Second, output_length, input_length, Library, Model_Name |
| Unique filter | `Library = vLLM` (change `FILTER_LIBRARY` in `config.py` only with instructor approval) |
| Comparison groups | Short input (≤ 200 tokens) vs Long input (≥ 1000 tokens) |

Units are not documented on the dataset page; latency and TTFT are treated as seconds (see Limitations).

## Retained from Activity 10 → new features
- **Retained:** Flask + Jinja2 templates, Flask-WTF forms, Flask-SQLAlchemy (SQLite) user model, Flask-Login, shared `base.html`, protected-page pattern.
- **New:** animated auth pages, password confirmation, POST + CSRF logout with animated confirmation, `analysis/` pipeline (NumPy), dashboard, dataset view, methodology page, protected output downloads, error handling.

## Setup (Windows PowerShell)
```powershell
py -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```
1. Download the CSV (see `data/README.txt`) to `data/LLM-inference-benchmark-3.csv`.
2. Copy your logo to `static/images/TUP.png`.
3. **Secret key:** set `SECRET_KEY` in your environment (see `.env.example`), for example
   `$env:SECRET_KEY = "a-long-random-string"`. If it is not set, a random key is generated once into `instance/secret.key` (git-ignored).
4. **Database:** the empty account database `instance/app.db` is created automatically on the first launch. No accounts are included.

## Run
```powershell
py app.py
```
Open http://127.0.0.1:5000/

## Use
1. **Sign Up** (valid email, password ≥ 8 characters, matching confirmation) → **Sign In** → the protected dashboard opens.
2. Press **▶ Run Analysis** to regenerate everything from the original CSV (load → standardize → filter → clean → analyze → visualize → export).
3. Animations: use ▶ Play / ⏸ Pause under each figure in the dashboard.
4. **Sign Out** (button in the navigation) ends the session and shows the animated confirmation with a link back to Sign In.
   Opening `/dashboard` afterwards redirects to Sign In.

## Project layout
```
app.py  models.py  forms.py  config.py
analysis/   loader.py cleaning.py stats.py visuals.py pipeline.py
templates/  base, auth_base, login, register, signed_out, home, dashboard, dataset, about, error
static/     css/ (public interface CSS only), images/
data/       original CSV (you add it) + cleaned_data.csv (generated)
outputs/    static/ (PNG) · animations/ (HTML) · tables/ (CSV/JSON); served only through login-protected routes
```

## Reproducibility notes
- Statistics use NumPy with sample conventions (`ddof = 1`); skewness is the Fisher–Pearson coefficient g1; outliers use Tukey IQR fences (k = 1.5) and are flagged, not removed.
- `latency_per_token_ms = 1000 × latency ÷ token_count` is a **derived estimate**, not a measured value.
- Run `pip freeze > requirements.txt` after testing in your own environment to record the exact versions you demonstrate.

## Known limitations
- Benchmark runs, not production request logs; there is no timestamp, so the animations use category / cumulative-observation frames.
- Whether "Latency" includes queuing or preprocessing is not documented by the dataset.
- Associations are not causal; statistical outliers are not confirmed faults.
- SQLite and the Flask development server are for local demonstration; scalability was not measured.
