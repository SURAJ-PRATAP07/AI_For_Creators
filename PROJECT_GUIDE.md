# PROJECT_GUIDE.md — SPEND IT RIGHT

> **Permanent Source of Truth** for development of **SPEND IT RIGHT** — EnCode 2027 – Code to Innovate Hackathon (in association with Live2.ai).
> Read this file before making any significant change. Update it whenever architecture, data sources, metrics, or phase status change.

---

## 1. Project Objective & Problem Statement

- **Hackathon:** EnCode 2027 – Code to Innovate Hackathon (with Live2.ai)
- **Problem Statement:** *"SPEND IT RIGHT – Designing an AI-Native Way to Plan Creator Campaigns"*
- **Objective:** Build a functional, production-quality, AI-native campaign planning co-pilot that replaces static influencer spreadsheets and search engines with a decision engine grounded in real historical post data, trained machine learning predictions, anomaly/relevance auditing, and mathematical budget optimisation.

### Core User Need
A non-technical marketing manager enters a campaign brief in natural language with a budget (e.g., *"We are launching a sunscreen brand targeting college students aged 18–25 in India. Our total budget is ₹10,00,000. Our primary objective is maximum engagement. We prefer authentic creators who make skincare, lifestyle and college-related content."*).

Without filling out complex forms, the system automatically determines:
1. **Which creators** should be selected.
2. **Why** each creator is selected (and why alternatives were not).
3. **How much budget** should be allocated (and sponsored post counts).
4. **Expected views and engagements**, with calibrated low–high ranges.
5. **Reliability** of each creator's historical performance metrics.
6. **Which topics/categories** are likely to trend in coming weeks.
7. **Uncertainties and risks** associated with the recommendation.
8. **How the plan changes dynamically** when the manager adjusts the budget, constraints, objective, or challenges a pick.

---

## 2. Complete Functional Requirements

| ID | Requirement | Description |
|----|-------------|-------------|
| FR-1 | Natural-Language Brief Parsing | LLM converts free-text campaign prompt into a validated structured brief (`product`, `target_audience`, `budget`, `currency`, `objective`, `preferred_categories`, `restrictions`, `risk_tolerance`). Ask only essential clarification questions. |
| FR-2 | Trend Forecasting | Trend Scout analyses historical post time series to score growing, stable, and declining categories with momentum, confidence, and limitations. |
| FR-3 | ML Performance Prediction | Influencer Intel loads a **team-trained** ML model (not an LLM prompt) trained on real historical posts to predict future post views/engagement plus calibrated 80% prediction intervals and comparison against recent creator average. |
| FR-4 | Reliability & Relevance Auditing | Campaign Auditor detects unusual engagement patterns, sudden anomalies, inconsistencies, insufficient history, and brand-content relevance—framing flags as risk signals, never fraud accusations. |
| FR-5 | Multi-Agent Conflict Resolution | Central engine combines outputs from all three agents with configurable weights, penalises risk, lowers confidence on agent disagreement, and applies documented eligibility rules. |
| FR-6 | Dynamic Budget Optimisation | LP/MILP solver (PuLP or OR-Tools) maximises expected engagement or views under budget, creator caps, diversity, relevance, and eligibility constraints. Any budget/constraint change triggers genuine re-optimisation. |
| FR-7 | Conversational Replanning (Co-Pilot) | Manager can challenge selections, reduce/increase budget, switch objective, exclude creators, focus categories, or tighten risk tolerance using actual stored outputs and re-run logic. LLM never invents metrics. |
| FR-8 | Transparent Uncertainty & Labels | Every prediction displays uncertainty ranges; simulated prices/costs are explicitly labelled throughout UI and outputs. |
| FR-9 | Mandatory Evaluation Suite | Executes temporal evaluation, baseline comparisons (recent average + LLM), 80% interval calibration check, and historical campaign allocation backtest vs. most-followed creators. |
| FR-10 | Non-Technical SaaS UI | Five clean Streamlit screens focused on business decisions, with technical evaluation clearly organised for judges. |

---

## 3. Official Hackathon Judging Criteria & Weightage

| Criterion | Weight | How This Project Scores High |
|-----------|--------|------------------------------|
| **AI-Native Experience** | **40%** | Natural-language brief → minimal friction → proactive multi-agent co-pilot → genuine conversational replanning and trade-off explanation (feels like a marketing colleague, not a search filter). |
| **Prediction & Reasoning** | **40%** | Real ML model trained on real chronological post data (not LLM-only), measurable gain over baselines, calibrated 80% intervals, transparent conflict resolution, auditable risk signals, and optimisation backtest vs. follower-count heuristic. |
| **Technical Execution** | **20%** | Clean modular Python architecture, zero data leakage, reproducible training pipeline, real LP/MILP optimisation, error handling, tests, clear documentation, and live verified Streamlit deployment. |

---

## 4. Complete System Architecture

### 4.1 Runtime Campaign Planning Pipeline

```mermaid
flowchart TD
    A["Brand Manager"] --> B["Streamlit UI"]
    B --> C["Natural Language Goal Parser (LLM)"]
    C --> D["Structured Campaign Brief"]
    D --> E["Data Processing & Creator Feature Store"]
    E --> F["Agent 1: Trend Scout"]
    E --> G["Agent 2: Influencer Intel (Trained ML)"]
    E --> H["Agent 3: Campaign Auditor"]
    F --> I["Conflict Resolution & Creator Scoring Engine"]
    G --> I
    H --> I
    I --> J["Budget Optimisation Engine (PuLP / OR-Tools)"]
    J --> K["Expected Campaign Outcomes & Uncertainty"]
    K --> L["LLM Explanation Layer (Grounded)"]
    L --> M["Streamlit Recommendation UI"]
    M --> N["Manager Feedback & Co-Pilot Replanning"]
    N -->|"Re-run Scoring / Optimisation"| I
```

### 4.2 Offline Model Training Pipeline

```mermaid
flowchart LR
    R["Historical Real Posts"] --> C["Data Cleaning & Validation"]
    C --> FE["Leakage-Free Feature Engineering"]
    FE --> S["Chronological Train / Val / Test Split"]
    S --> T["Train Influencer Intel (XGBoost + Baselines)"]
    T --> EV["Evaluation & Interval Calibration"]
    EV --> M["Saved Model Artifacts (models/)"]
    M --> AG["Loaded at Runtime by Influencer Intel"]
```

**Architecture Principle:** The Streamlit runtime **always loads saved trained model artifacts** from `models/`. It never retrains on user requests and never falls back to hardcoded predictions.

---

## 5. AI Agents & Central Orchestration

### Agent 1: Trend Scout (`agents/trend_scout.py`)
- **Purpose:** Identify content topics/categories likely to grow over the coming weeks.
- **Responsibilities:** Time-series aggregation per category; rolling moving averages; period-over-period growth rates; optional exponential smoothing (`statsmodels`) when series length permits; classify momentum (`growing`, `stable`, `declining`); compute normalised `trend_score` (0–100); explain drivers; report `confidence` and data limitations (e.g., sparse weeks, short horizon).
- **Method:** Pandas, NumPy, Statsmodels (statistical trend analysis, no unnecessary complexity).

### Agent 2: Influencer Intel (`agents/influencer_intel.py`)
- **Purpose:** Predict likely performance of a creator's upcoming post using our **trained ML model**.
- **Responsibilities:** Load saved model and feature metadata; generate `predicted_views` and (where dataset supports reliably) `predicted_engagement`; output calibrated 80% prediction interval `[low, high]`; compute delta vs. creator's recent average/median; surface top feature contributions/explanation; return model confidence and sample size.
- **Key Rule:** An LLM prompt alone does **not** satisfy this agent.

### Agent 3: Campaign Auditor (`agents/campaign_auditor.py`)
- **Purpose:** Evaluate metric reliability, data sufficiency, and brand-content alignment.
- **Responsibilities:**
  - Anomaly detection via `IsolationForest` + statistical z-score / IQR checks on engagement rate, view spikes, and like-to-comment consistency.
  - Rule-based data sufficiency checks (minimum historical post count, recency, missing fields).
  - Brand-content relevance scoring using TF-IDF cosine similarity (or lightweight sentence embeddings if feasible/needed) comparing creator captions/category against the campaign brief.
  - Output `audit_risk_score` (0–100, higher = riskier), `brand_relevance_score` (0–100), `data_sufficiency_flag`, structured `risk_flags`, and plain-language explanations.
- **Compliance & Ethics Rule:** Unusual engagement patterns are **risk signals**, never proof of fake followers or fraud. Language must remain neutral and non-defamatory.

### Central Conflict Resolution & Scoring Engine (`agents/conflict_resolver.py`)
- **Purpose:** Ensure all three agents jointly govern a single unified recommendation.
- **Configurable Scoring Formula** (weights stored in `utils/config.py`, exposed for evaluation/tuning—not treated as fixed truth):
  - `composite_score` combines normalised:
    - `+ w_intel * predicted_performance_score` (objective-aware: engagement vs. views)
    - `+ w_trend * trend_score`
    - `+ w_relevance * brand_relevance_score`
    - `- w_risk * audit_risk_score`
    - `- w_uncertainty * uncertainty_penalty`
    - `- w_insufficiency * data_insufficiency_penalty`
- **Conflict Detection:** When agents strongly disagree (e.g., high predicted views + high trend score, but high audit risk or low relevance), flag `agent_conflict = True`, document the trade-off, and reduce `recommendation_confidence`.
- **Eligibility Rules:** Exclude creators only when documented rules fail (e.g., hard manager exclusion, minimum brand relevance threshold, critically insufficient history, or extreme risk cap when manager sets low risk tolerance).
- **Emerging Creator Fairness:** Score/objective evaluates predicted engagement/value **per unit cost**, not raw follower count.

---

## 6. Data Requirements & Unified Dataset Structure

### Data Sourcing Rules
- Live2.ai does **not** provide a dataset.
- Use only publicly accessible, legally/technically permitted datasets.
- **Preferred starting source:** YouTube public data (via YouTube Data API v3, or properly licensed Kaggle / Hugging Face YouTube/creator datasets).
- **Prohibited:** Unauthorised Instagram scraping or assuming public visibility grants unrestricted collection rights.
- **Privacy:** Anonymise creator identities (`creator_id` such as `CR_001`, `CR_002`, ...) in all outputs, repos, and submitted reports. Never contact creators.
- **Honesty:** Inspect candidate datasets first for post count, creator count, date span, missing values, and consistent creator IDs before finalizing. Document exact source and licence in `docs/data_sources.md`. Never fabricate real data; if any component (like creator sponsorship pricing) is simulated, label it explicitly as `SIMULATED`.

### Unified Dataset Schema (`data/processed/posts_unified.parquet` / CSV / SQLite)

| Column | Type | Description |
|--------|------|-------------|
| `creator_id` | string | Anonymised stable creator identifier (e.g., `CR_001`) |
| `platform` | string | Source platform (e.g., `youtube`) |
| `post_id` | string | Unique post identifier |
| `post_date` | datetime (UTC) | Publication timestamp |
| `follower_count` | float/int | Subscribers/followers known **prior to publication** (or documented proxy limitation) |
| `content_category` | string | Standardised content category / topic |
| `content_format` | string | e.g., `short`, `video`, `reel`, etc. |
| `caption` | string | Title + description/caption text (for text & relevance features) |
| `views` | int/float | Actual realised post views (target) |
| `likes` | int/float | Actual realised likes (post-publication — target component only, never current-post feature) |
| `comments` | int/float | Actual realised comments (post-publication — target component only, never current-post feature) |
| `shares` | float (nullable) | Shares if provided by source dataset |
| `engagement_rate` | float | `(likes + comments + shares_if_avail) / max(views, 1)` (computed post-publication) |

*Additional engineered features (strictly lagged/pre-publication) will be documented in `docs/model_methodology.md` during Phases 1–2.*

### Creator Price Table (Clearly Labelled Simulated if Unavailable)
- `creator_id`, `estimated_price_inr`, `price_source` (`"SIMULATED"` or verified source), `pricing_basis` (formula documented, e.g., tier/CPV-based benchmark).

---

## 7. ML Model Architecture & Training Methodology

- **Primary Model:** `XGBoost Regressor` (target: `log1p(views)` to stabilize heavy-tailed distributions, inverted with `expm1` at inference; evaluated in original scale).
- **Secondary Target:** `log1p(engagement)` (i.e., `likes + comments [+ shares]`), trained if dataset supports reliable non-null measurement.
- **Optional Comparison Models:** `LightGBM` and/or `RandomForestRegressor` for benchmarking.
- **Preprocessing & Evaluation:** `scikit-learn` pipelines (`ColumnTransformer`, `OneHotEncoder`/`OrdinalEncoder`, imputers).
- **Pre-Publication Input Features (strictly lagged/known before `post_date`):**
  - `follower_count` (only if pre-publication or explicitly audited limitation)
  - Lagged post views (`lag_1`, `lag_2`, `lag_3`), rolling mean/median/std views over past *k* posts (`shift(1)`)
  - Lagged likes, comments, engagement rate, rolling average engagement rate (`shift(1)`)
  - Posting frequency & days since previous post
  - Creator historical trend slope (computed strictly from prior posts)
  - `content_category`, `content_format`, calendar features (day of week, month)
  - Caption/text features available at publish time (length, keyword/TF-IDF signals if helpful)
- **Prediction Intervals (80% target):** Quantile regression (e.g., XGBoost `reg:quantileerror` at α ∈ {0.10, 0.90}) and/or split-conformal / calibrated residual quantiles computed on the **validation set** (never the test set). Actual coverage verified on the chronological test set.
- **Model Persistence:** Save model artifacts, feature columns, encoder/pipeline, calibration quantiles, and evaluation report JSON in `models/`.

---

## 8. Budget Optimisation Methodology

- **Solver:** `PuLP` (CBC open-source solver) — Mixed-Integer Linear Programming (MILP) (switch to OR-Tools only if needed).
- **Decision Variables:**
  - $x_i \in \{0, 1, \dots, M_i\}$: number of sponsored posts allocated to creator $i$ (integer).
  - $y_i \in \{0, 1\}$: binary indicator whether creator $i$ is selected (for diversity constraints).
- **Objective Function (configurable by campaign brief / co-pilot):**
  - *Engagement objective:* maximise $\sum_i x_i \cdot \hat{E}_i \cdot \text{modifier}_i$
  - *Views objective:* maximise $\sum_i x_i \cdot \hat{V}_i \cdot \text{modifier}_i$
  - *Risk-adjusted variant:* apply transparent penalty/multiplier from `composite_score` / `audit_risk_score` / `trend_score` so all three agents influence allocation.
  - Note: Optional diminishing returns (e.g., 2nd/3rd post per creator discounted) if clearly documented.
- **Constraints:**
  1. **Budget:** $\sum_i c_i x_i \le B$ where $c_i$ is creator price (clearly marked `SIMULATED` if estimated).
  2. **Per-creator spend cap:** $c_i x_i \le \text{max\_share} \cdot B$ (e.g., ≤ 35% of budget).
  3. **Max sponsored posts per creator:** $x_i \le M_i \cdot y_i$ (e.g., $M_i \in \{1, 2, 3\}$).
  4. **Minimum brand relevance:** exclude creators with `brand_relevance_score < threshold`.
  5. **Creator diversity:** minimum count of distinct creators / category cap when feasible.
  6. **Risk & eligibility:** exclude ineligible creators, manager-excluded creators, or those exceeding max risk tolerance.
- **Dynamic Replanning:** Changing budget (e.g., ₹10,00,000 → ₹6,00,000), objective, risk tolerance, category focus, or exclusions **always re-runs the MILP solver** from scratch — never proportional scaling.
- **Infeasibility Handling:** Return a clear user-facing diagnostic message explaining which constraint made the plan infeasible and suggesting concrete relaxations.

---

## 9. Technology Stack

| Layer | Technology | Notes |
|-------|------------|-------|
| Frontend / UI | `Streamlit` | Multi-page app (`Home.py` + `pages/`) |
| Language | Python `3.10.11` (compatible with `3.11+` target) | Currently installed locally; check all package wheels |
| Data Processing | `pandas`, `numpy` | Parquet/CSV handling & feature engineering |
| Machine Learning | `scikit-learn`, `xgboost` (optional: `lightgbm`) | Primary Influencer Intel pipeline |
| Forecasting | `pandas`, `statsmodels` | Trend Scout time-series analysis |
| Anomaly Detection | `scikit-learn` (`IsolationForest`) | Campaign Auditor |
| Optimisation | `PuLP` (CBC solver) | MILP budget allocation |
| LLM Integration | Configurable (`Gemini API` via `google-genai` or `OpenAI API`) | Env vars / Streamlit secrets; deterministic fallback notice if key absent |
| Visualisation | `plotly` | Interactive charts |
| Storage | `sqlite3` | Local persistence for campaign briefs, plans, runs & audit logs |
| Version Control | Git / GitHub | Repository not yet initialized as `.git` |
| Deployment | Streamlit Community Cloud | Connected to GitHub repo |

---

## 10. Complete Application Workflow (5 Screens)

1. **Screen 1 — Campaign Brief (`pages/1_Campaign_Planner.py`)**
   - Conversational natural-language input; LLM extracts structured brief into editable confirmation summary (minimal fields, essential clarifications only). Triggers pipeline execution and persists run in SQLite.
2. **Screen 2 — AI Analysis (`pages/2_Agent_Analysis.py`)**
   - Unified view of all three agents' outputs: Trend Scout momentum/confidence, Influencer Intel predictions & 80% intervals, Campaign Auditor risk flags/relevance/data sufficiency, plus conflict-resolution breakdown showing how disagreements altered scores & confidence.
3. **Screen 3 — Recommended Campaign Plan (`pages/3_Campaign_Recommendations.py`)**
   - Selected anonymised creators, category, spend (`SIMULATED` badge where applicable), sponsored post count, predicted views/engagement & intervals, relevance, audit risk, selection rationale, campaign-level totals, budget utilisation, and interactive budget/constraint summary.
4. **Screen 4 — AI Campaign Co-Pilot (`pages/4_AI_Copilot.py`)**
   - Natural-language Q&A and replanning chat: *"Why Creator A over B?"*, *"Reduce budget to ₹6 lakh"*, *"Prioritise engagement"*, *"Remove Creator C"*, *"Lower-risk alternatives"*, *"Why is confidence low?"*. Parses intent into concrete actions, re-runs scoring/MILP where needed, compares before vs. after plans, and grounds every number in actual stored results.
5. **Screen 5 — Model Insights & Evaluation (`pages/5_Model_Evaluation.py`)**
   - Technical judge view: dataset stats & provenance, feature list, training methodology, temporal split results (MAE, RMSE), baseline comparisons (recent average & LLM), 80% prediction interval coverage, historical allocation backtest (system vs. most-followed), and honest limitations.

---

## 11. Planned Folder & File Structure — Repository: `AI_For_Creators`

*(Create files only when implemented — do NOT create empty placeholders. Each phase has a clean, standalone runner script under `scripts/` so teammates can review, run, and reproduce each phase independently while reusing shared modular packages with zero duplication.)*

```text
AI_For_Creators/
├── PROJECT_GUIDE.md
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── Home.py
├── scripts/
│   ├── phase1_collect_data.py
│   ├── phase1_build_dataset.py
│   ├── phase2_train_evaluate.py
│   ├── phase3_run_agents.py
│   ├── phase4_run_optimisation.py
│   └── phase4_backtest.py
├── pages/
│   ├── 1_Campaign_Planner.py
│   ├── 2_Agent_Analysis.py
│   ├── 3_Campaign_Recommendations.py
│   ├── 4_AI_Copilot.py
│   └── 5_Model_Evaluation.py
├── agents/
│   ├── trend_scout.py
│   ├── influencer_intel.py
│   ├── campaign_auditor.py
│   └── conflict_resolver.py
├── ml/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── predict.py
│   ├── evaluation.py
│   └── calibration.py
├── optimisation/
│   ├── budget_optimizer.py
│   └── constraints.py
├── llm/
│   ├── goal_parser.py
│   ├── explanation_engine.py
│   └── copilot.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
├── models/
├── utils/
│   ├── config.py
│   ├── database.py
│   ├── validation.py
│   └── helpers.py
├── tests/
└── docs/
    ├── system_architecture.md
    ├── data_sources.md
    └── model_methodology.md
```

---

## 12. API & Module Communication Specifications

Modules communicate via typed Python `dataclass` objects / validated dictionaries (JSON-serialisable for SQLite storage and LLM grounding):

- **`CampaignBrief` (`llm/goal_parser.py` → all modules):**
  `brief_id`, `raw_prompt`, `product`, `target_audience`, `budget_inr`, `objective` (`"engagement" | "views"`), `preferred_categories: list[str]`, `excluded_creators: list[str]`, `risk_tolerance` (`"low" | "medium" | "high"`), `category_focus_boost: dict[str, float]`, `clarifications_needed: list[str]`.
- **`TrendReport` (`agents/trend_scout.py` → `conflict_resolver.py`):**
  Per-category `trend_score`, `momentum_label`, `growth_rate`, `recent_avg_engagement`, `confidence`, `explanation`, `limitations`, plus forecast window metadata.
- **`CreatorPrediction` (`agents/influencer_intel.py` → `conflict_resolver.py`):**
  `creator_id`, `predicted_views`, `views_low_80`, `views_high_80`, `predicted_engagement`, `eng_low_80`, `eng_high_80`, `recent_avg_views`, `recent_avg_engagement`, `delta_vs_avg_pct`, `confidence`, `model_version`, `feature_explanations`.
- **`AuditReport` (`agents/campaign_auditor.py` → `conflict_resolver.py`):**
  `creator_id`, `audit_risk_score`, `anomaly_score`, `brand_relevance_score`, `data_sufficiency` (`"sufficient" | "limited" | "insufficient"`), `risk_flags: list[str]`, `explanation`.
- **`ScoredCreator` (`agents/conflict_resolver.py` → `budget_optimizer.py`):**
  Aggregated record holding all three agent outputs, `composite_score`, `recommendation_confidence`, `agent_conflict: bool`, `conflict_reason`, `eligible: bool`, `ineligibility_reason`, `estimated_price_inr`, `price_label` (`"SIMULATED"` or verified).
- **`CampaignPlan` (`optimisation/budget_optimizer.py` → UI, SQLite, `llm/explanation_engine.py`, `llm/copilot.py`):**
  `plan_id`, `brief_id`, `solver_status`, `budget_inr`, `total_spend_inr`, `budget_utilisation_pct`, `selected_creators: list[AllocationItem]`, `totals` (views/engagement point + interval), `excluded_summary`, `constraints_used`, `price_disclaimer`, `created_at`.
- **LLM Grounding Contract:** `explanation_engine.py` and `copilot.py` receive serialised `CampaignPlan` + `ScoredCreator` records as read-only context. Numeric claims must match tool/stored outputs verbatim; copilot action commands return structured directives that trigger deterministic Python re-execution.

---

## 13. Data Validation & Leakage-Prevention Rules

1. **Chronological Split Only:** Sort posts by `post_date` ascending. Split into Train (oldest), Validation (middle), Test (newest). Zero random K-fold shuffling across time.
2. **Pre-Publication Cutoff:** When generating features for post $t$ of creator $c$, strictly use posts with `post_date < post_date_t` (implement via `.groupby("creator_id").shift(1)` before any rolling/expanding aggregation).
3. **Forbidden Features:** Same-post `views`, `likes`, `comments`, `shares`, `engagement_rate`, or future aggregates may **never** appear in `X`.
4. **Automated Leakage Unit Test:** `tests/` must verify that perturbing/masking test-period targets never changes training/feature values for earlier posts, and that `max(train.post_date) <= min(val.post_date) <= min(test.post_date)`.
5. **Scaler / Encoder / Calibrator Isolation:** Fit imputers, encoders, TF-IDF vectorisers (for model features), and conformal residual quantiles strictly on Train/Validation as appropriate — never on Test.
6. **Input Validation:** Check missing timestamps, negative views/likes/comments, duplicate `(platform, post_id)`, extreme outlier parsing errors, and consistent `creator_id` mapping. Log dropped rows transparently.
7. **Anonymisation Check:** Strip raw creator handles, channel URLs, emails, and PII before persisting `data/processed/` outputs or rendering UI.

---

## 14. Testing & Model Evaluation Requirements

### Four Mandatory Official Evaluation Tests
1. **Test 1 — Temporal Evaluation:** Train on older posts, validate on middle window, test on newest unseen posts. Report `MAE`, `RMSE`, and (where helpful) `MAPE`/`R²` on original view/engagement scale.
2. **Test 2 — Baseline Comparison:** Compare our trained Influencer Intel model against:
   - Baseline A: Creator's recent historical average performance (same pre-publication window).
   - Baseline B: LLM prompted to predict post views/engagement using the exact same pre-publication creator info (clearly document sample size if API-cost-limited, and cache results reproducibly).
3. **Test 3 — Prediction Interval Calibration:** Report exact empirical coverage of the nominal 80% prediction interval on the chronological test set, plus mean interval width. Never claim calibrated without displaying measured coverage.
4. **Test 4 — Campaign Allocation Backtest:** On historical test-period posts under identical budget and identical assumed (`SIMULATED`) creator prices, compare:
   - **SPEND IT RIGHT** recommended creators (using only pre-test info to plan)
   - **Naive baseline:** Top most-followed creators.
   Report realised views, realised engagement, budget utilisation, and predicted-vs-realised variance with Plotly visualisations.

### Software & Functional Tests (`tests/`)
- Unit tests for data validation & temporal leakage prevention.
- Unit tests for Trend Scout, Campaign Auditor, Conflict Resolver weight/eligibility logic.
- Unit tests for Budget Optimizer: budget constraint respected, dynamic budget reduction (₹10L → ₹6L) genuinely re-optimises, exclusion removes creator, infeasibility handled gracefully.
- End-to-end smoke test of brief → agents → scoring → optimiser → grounded explanation.

---

## 15. Deployment Instructions

1. **Local Environment Setup:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Secrets & Environment Variables:**
   - Copy `.env.example` → `.env` (never commit `.env`).
   - Configure `LLM_PROVIDER` (`gemini` or `openai`), `GEMINI_API_KEY` or `OPENAI_API_KEY`, and optionally `YOUTUBE_API_KEY` for data collection.
   - For Streamlit Community Cloud, add identical keys in **App Settings → Secrets** (TOML format; mirror `.streamlit/secrets.toml` locally, excluded by `.gitignore`).
3. **Pre-Run Verification:** Confirm trained artifacts exist in `models/` and processed dataset exists in `data/processed/` before launching.
4. **Run Locally:**
   ```powershell
   streamlit run Home.py
   ```
5. **Deploy to Streamlit Community Cloud:**
   - Push clean branch (no `.env`, no API keys, no raw unauthorized PII) to GitHub.
   - Connect repo & `Home.py` entrypoint in Streamlit Community Cloud.
   - Configure secrets, deploy, and smoke-test all 5 screens + budget replanning on the **live deployed URL**.

---

## 16. MANDATORY DEVELOPMENT RULES

- Always read `PROJECT_GUIDE.md` before making significant changes.
- Follow the documented architecture.
- Never create unnecessary files, duplicate modules or redundant implementations.
- Never rewrite working code without a clear reason.
- Never generate fake model metrics or fabricated dataset results.
- Never hardcode predictions to make the interface look impressive.
- Every displayed numerical prediction must come from actual data, a trained model, a documented simulation or explicit user input.
- Clearly label simulated creator prices, campaign costs and other simulated values.
- Never claim that a model is trained if it is only an LLM prompt.
- Never use future information to predict historical posts.
- Never silently ignore errors.
- Use environment variables and Streamlit secrets for API keys.
- Never expose API keys or credentials in GitHub.
- Write clean, modular, documented Python code.
- Add appropriate error handling.
- Keep the application usable for a non-technical marketing manager.
- Prioritise functional implementation over unnecessary visual complexity.
- Never create placeholder functionality and present it as complete.
- Update `PROJECT_GUIDE.md` whenever the architecture or implementation changes.
- Maintain a development progress checklist in the guide.

---

## 17. Environment Snapshot & Development Progress Checklist

### Environment Snapshot (Observed 2026-12-29)
- **Workspace:** `c:\Users\Suraj\Desktop\Project\ai hackathon hri`
- **GitHub Repository Name:** `AI_For_Creators` (local `.git` initialised on branch `main`; remote URL not yet attached)
- **Python:** `Python 3.10.11` (`C:\Users\Suraj\AppData\Local\Programs\Python\Python310\python.exe`)
- **Git:** `git version 2.53.0.windows.2`
- **Collaboration Convention:** Clean, typed, documented Python modules per concern, plus standalone per-phase runnable scripts under `scripts/` so teammates can reproduce and review each phase independently without duplicating code.

### Phase-by-Phase Progress

- [x] **PHASE 0 — Documentation & Project Planning**
  - [x] Inspect workspace and git/Python environment
  - [x] Create `PROJECT_GUIDE.md`
  - [x] Review and re-read `PROJECT_GUIDE.md`
  - [x] Initialise local git repo (`AI_For_Creators`), `.gitignore`, and `.env.example`
  - [ ] Connect GitHub remote URL & obtain `YOUTUBE_API_KEY` (and LLM key)
  - [ ] Begin Phase 1 data collection & pipeline
- [x] **PHASE 1 — Data Pipeline** *(verified on real YouTube dataset)*
  - [x] Select & document primary real data source (YouTube Data API v3) and simulated price formula in `docs/data_sources.md`
  - [x] Build quota-efficient collector (`scripts/phase1_collect_data.py`)
  - [x] Build cleaning, anonymisation & simulated pricing module (`ml/preprocessing.py`) and validator (`utils/validation.py`)
  - [x] Build leakage-free feature engineering (32 features incl. format-specific Shorts vs. long-form history; snapshot `follower_count` removed) & chronological split (`ml/feature_engineering.py`)
  - [x] Build Phase 1 runner (`scripts/phase1_build_dataset.py`) and automated leakage tests (`tests/test_phase1_leakage.py` — 5/5 passed)
  - [x] Collect real YouTube data (`2,739` raw posts, `58` creators, `718 / 10,000` quota units) → privacy/maturity filter (`1,862` mature posts, `56` creators)
  - [x] Build processed CSV/Parquet dataset, simulated view-only prices & verify `eda_summary.json`
- [x] **PHASE 2 — Machine Learning (Influencer Intel)** *(complete & upgraded — `intel-20261230-1414`)*
  - [x] Build chronological train/val/test split (`1,264 / 268 / 274`)
  - [x] Controlled benchmark suite (`scripts/phase2_experiments.py` → `models/experiment_report.json`): RF, ExtraTrees, HGB L2/L1, XGBoost, LightGBM, residual targets, Ridge, paired bootstrap CIs, feature ablation, creator-grouped 5-fold CV & top-50 errors
  - [x] Promoted **`rf_hgb_l1_ensemble`** (pure sklearn, selected strictly on val `RMSE log1p`: Views `1.2219`, Engagement `1.2754`) over old `random_forest` baseline (`models/baseline_snapshot.json`)
  - [x] Baseline A (recent 5-post average): Views MAE **+25.46%** (`RMSE log1p` **+19.48%**), Engagement MAE **+16.35%** (`RMSE log1p` **+12.67%**, sig. better on paired bootstrap)
  - [x] Baseline B (`gemini-3.5-flash-lite` JSON mode, `n=33/50` random test posts): Trained ML beat Gemini by **+43.7% lower MAE** and **+0.701 R²** (`models/baseline_llm_predictions.csv`)
  - [x] Upgraded to **Mondrian volatility-bucketed 80% split-conformal intervals** (Views **77.7% ± 4.9%**, Engagement **80.3% ± 4.7%**) + slice coverage audits + P01–P99 feature-range shift flags
  - [x] Save artifacts & metrics in `models/`; document in `docs/model_methodology.md`; `tests/test_phase2_ml.py` passed (3/3)
- [x] **PHASE 3 — Three Agents & Conflict Resolution** *(complete & verified)*
  - [x] Implement Trend Scout (`agents/trend_scout.py` — Statsmodels damped Holt + `<3d` maturity filter + within-creator same-store median momentum to eliminate channel-mix bias)
  - [x] Implement Influencer Intel (`agents/influencer_intel.py` — loads saved trained model)
  - [x] Implement Campaign Auditor (`agents/campaign_auditor.py` — IsolationForest + rules + TF-IDF relevance on creator's **latest 25** posts, neutral non-defamatory wording)
  - [x] Implement Conflict Resolution & Scoring Engine (`agents/conflict_resolver.py` — log ratio-to-max normalisation, configurable weights, conflict detection, confidence degradation)
  - [x] Verify via `scripts/phase3_run_agents.py` & `tests/test_phase3_agents.py` (13/13 total pytest tests passed)
- [x] **PHASE 4 — Budget Optimisation** *(complete, audited & verified)*
  - [x] Implement MILP optimiser & constraints (`optimisation/constraints.py`, `optimisation/budget_optimizer.py` — PuLP CBC with binary slot expansion, diminishing returns & `0.50/0.50` multi-agent objective modifier)
  - [x] Verify dynamic re-optimisation across 4 scenarios (`scripts/phase4_run_optimisation.py`): ₹10L→₹6L completely re-solved (`7` posts → `14` posts, new emerging mix), objective switch (`4.87M` → `5.31M` views), low-risk + exclusion
  - [x] Implement & verify **Test 4: 6-window rolling Time Machine backtest** (`scripts/phase4_backtest.py` → `models/backtest_report.json`): `model_hgb` **4/6 wins** (+3.35% avg vs. most-followed), `model_rf` **3/6 wins** (**3/3** in latest full-history windows)
  - [x] Automated Phase 4 tests (`tests/test_phase4_optimisation.py` — **13/13 total pytest passed**)
- [x] **PHASE 5 — LLM & Streamlit Application** *(complete & verified)*
  - [x] Implement configurable LLM client, goal parser, grounded explanation engine & conversational co-pilot (`llm/client.py`, `llm/goal_parser.py`, `llm/explanation_engine.py`, `llm/copilot.py`)
  - [x] Build SQLite persistence store & shared pipeline/theme helpers (`utils/database.py`, `utils/helpers.py`)
  - [x] Build `Home.py` and all 5 SaaS screens (`pages/1_Campaign_Planner.py` → `pages/5_Model_Evaluation.py`)
  - [x] End-to-end integration verified (`tests/test_phase5_end_to_end.py`)
- [x] **PHASE 6 — Testing & Repository Readiness** *(local verification & GitHub push complete; cloud deploy click pending user)*
  - [x] Automated leakage, ML, agent, optimiser, parser, copilot & SQLite tests (16/16 passed)
  - [x] Syntax-check & live Streamlit HTTP smoke test verified
  - [x] Complete `docs/system_architecture.md`, `docs/data_sources.md`, `docs/model_methodology.md` & deployment-ready `README.md`
  - [x] Merged & hardened `proof-before-spend` branch (`utils/privacy.py`, `follower_count` leakage removal, `ml/time_machine.py` 6-window equal-k backtest, `optimisation/breaking_points.py`, `pages/6_Time_Machine.py`) + deterministic Campaign Verdicts (`RECOMMENDED` / `CONSIDER` / `NOT RECOMMENDED`, CPM, P10 conservative reach, reliability label, shift flag) & Screen 5 Upgrades/Diagnostics tab (**21/21 pytest** + **7/7 Streamlit AppTest** passing)
  - [ ] Connect & deploy on Streamlit Community Cloud + verify live URL (user click)
- [ ] **PHASE 7 — Hackathon Submission**
  - [x] Documented GitHub repository (`https://github.com/SURAJ-PRATAP07/AI_For_Creators`)
  - [ ] Live deployed application URL
  - [ ] PDF report (max 5 pages)
  - [ ] 2-minute demonstration video

### Final Acceptance Criteria
- [ ] Manager can enter a natural-language campaign goal
- [ ] LLM converts it into a structured campaign brief
- [ ] Real historical post data is available and documented
- [ ] Influencer Intel uses an actually trained ML model
- [ ] Model predictions are generated dynamically
- [ ] Trend Scout generates trend analysis
- [ ] Campaign Auditor generates reliability and relevance analysis
- [ ] All three agents influence the final recommendation
- [ ] Conflict resolution is implemented
- [ ] Budget optimiser generates a valid allocation
- [ ] Changing the budget changes the actual optimisation result
- [ ] Manager can challenge creator selections
- [ ] LLM explanations are grounded in actual system outputs
- [ ] Prediction uncertainty is visible
- [ ] Temporal testing is completed
- [ ] Baseline comparisons are completed
- [ ] Prediction interval coverage is measured
- [ ] Campaign allocation backtesting is completed
- [ ] Application runs successfully
- [ ] GitHub repository is documented
- [ ] Deployment is verified
- [ ] Five-page report is prepared
- [ ] Two-minute demo is prepared
