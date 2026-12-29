# AI_For_Creators — SPEND IT RIGHT

**EnCode 2027 – Code to Innovate Hackathon** (in association with **Live2.ai**)  
*Designing an AI-Native Way to Plan Creator Campaigns.*

An AI-native marketing campaign planning co-pilot built on **real YouTube post data**, a **team-trained ML performance predictor** with calibrated 80% intervals, **3 specialist AI agents**, **multi-agent conflict resolution**, **PuLP MILP budget optimisation**, and a **5-screen Streamlit SaaS application** with conversational replanning.

See [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) for the permanent architecture guide and checklist, [`docs/system_architecture.md`](docs/system_architecture.md) for diagrams, [`docs/data_sources.md`](docs/data_sources.md) for dataset provenance, and [`docs/model_methodology.md`](docs/model_methodology.md) for full ML evaluation results.

---

## Quick Start (Local & Teammate Setup)

```bash
git clone https://github.com/SURAJ-PRATAP07/AI_For_Creators.git
cd AI_For_Creators

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` → `.env` and add your keys (never commit `.env`):
- `YOUTUBE_API_KEY` — optional (only if re-collecting data via `scripts/phase1_collect_data.py`).
- `LLM_PROVIDER` (`gemini` or `openai`) + `GEMINI_API_KEY` or `OPENAI_API_KEY` — powers natural-language brief parsing, grounded explanations, and conversational Co-Pilot (explicit deterministic fallbacks activate if omitted).

### Launch the Streamlit App

```bash
streamlit run Home.py
```

### Reproduce Every Phase Independently

```bash
python -m pytest -v                        # Full automated test suite (16 tests incl. leakage)
python scripts/phase1_build_dataset.py     # Phase 1: Anonymised dataset + 34 lagged features
python scripts/phase2_train_evaluate.py    # Phase 2: Train, calibrate & evaluate Influencer Intel
python scripts/phase3_run_agents.py        # Phase 3: 3 specialist agents + Conflict Resolver
python scripts/phase4_run_optimisation.py  # Phase 4: Dynamic MILP scenarios (₹10L, ₹6L, views, low-risk)
python scripts/phase4_backtest.py          # Test 4: Historical backtest vs. Most-Followed Creators
```

---

## Current Results
Posts at least 30 days old at collection; fees are SIMULATED. Counts are as recorded at collection, not at a fixed post age.

80% range coverage: views 80.2%, engagement 79.1%.

Realised engagement per ₹1 lakh, 5 picks per strategy (predictor and selection only):

| Cutoff | Model | Recent average | Most followed |
|---|---|---|---|
| 2026-10-13 | 36,029 | 35,762 | 35,797 |
| 2026-10-31 | 22,051 | 20,046 | 21,313 |
| 2026-11-13 | 28,436 | 28,207 | 25,309 |
| 2026-11-21 | 33,284 | 29,079 | 27,865 |

The advantage over simple strategies is small and comes from only four windows.

## Streamlit Community Cloud Deployment
1. Push repository to GitHub (`SURAJ-PRATAP07/AI_For_Creators`).
2. In Streamlit Community Cloud → **New App** → select `SURAJ-PRATAP07/AI_For_Creators`, branch `main`, main file `Home.py`.
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   LLM_PROVIDER = "gemini"
   GEMINI_API_KEY = "your_key_here"
   ```
4. Deploy and smoke-test all 5 screens on the live URL.
