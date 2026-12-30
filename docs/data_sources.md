# Data Sources & Provenance — AI_For_Creators

## 1. Primary Real Post Dataset: YouTube Data API v3

- **Source:** Official Google **YouTube Data API v3** (`https://www.googleapis.com/youtube/v3`).
- **Collection Script:** `scripts/phase1_collect_data.py`
- **Processing Script:** `scripts/phase1_build_dataset.py`
- **API Terms:** Public video/channel metadata accessed strictly through the authorised official API using an individual API key stored in `.env` (never committed to GitHub). No unauthorised scraping is performed.
- **Categories Discovered:** `skincare`, `beauty`, `college_lifestyle`, `lifestyle`, `fitness`, `tech_gadgets` (region `IN`, English relevance — providing both target skincare/college creators and contrast categories for relevance auditing).
- **Anonymisation:** All raw channel IDs, titles, and URLs are stripped during preprocessing. Processed datasets only contain anonymised identifiers (`CR_001`, `CR_002`, ...). The private mapping is kept exclusively inside gitignored `data/raw/creator_id_map_private.json`.

### Known Dataset Limitations (Reported Honestly)
1. **`follower_count` is a snapshot metric:** YouTube Data API v3 exposes each channel's current subscriber count at collection time rather than historical per-post subscriber counts. This limitation is documented and accounted for during evaluation.
2. **`shares` is unavailable:** The public API does not return video share counts (`shares` is `null`); `engagement_rate` is defined strictly as `(likes + comments) / max(views, 1)`.
3. **Hidden metrics:** Channels hiding subscriber counts or videos without public `viewCount` are excluded transparently and counted in `data/processed/eda_summary.json`.

## 2. Privacy & Maturity Filtering (`utils/privacy.py`)

Before persisting processed datasets, `utils/privacy.py` applies:
- **Maturity cutoff:** drops posts `< 30 days old` relative to `collected_at_utc` (`2,739` raw → **`1,862` mature posts**, **`56` creators**), preventing newly uploaded immature videos from distorting trend or ML evaluation.
- **Timestamp flooring:** floors `post_date` to the hour.
- **Irreversible post IDs:** hashes `post_id` using an ephemeral unsaved salt (`P` + 12 hex chars).
- **Follower rounding:** rounds `follower_count` snapshot to 2 significant figures.
- **Topic-only captions:** retains only domain-relevant lowercase tokens from our expanded `TOPICS` allowlist (preserving high-signal skincare/beauty/college/fitness/tech terms like `sunscreen`, `spf`, `niacinamide`, `serum`, `acne`, `dermatologist`, `matte`, `earbuds`, `protein` while stripping names/URLs/free text).

## 3. Simulated Component: Creator Sponsorship Pricing

- **File:** `data/processed/creator_prices_simulated.csv`
- **Explicit Label:** Every row carries `price_source = "SIMULATED"`.
- **Why Simulated:** Real creator sponsorship fee cards are private commercial contracts unavailable via public APIs.
- **Updated Documented Formula (INR per sponsored video integration — `utils/config.py`):**
  ```text
  raw_fee = 15,000 + (0.55 × historical_median_views) + (0 × follower_count / 1,000)
  estimated_price_inr = round_to_nearest_5000(clip(raw_fee, 20,000, 350,000))
  ```
  *Note: `follower_fee_per_1k_inr` was set to `0` on the `proof-before-spend` merge so pricing depends strictly on historical median views (no snapshot subscriber bias in backtest comparisons).*
- During historical backtesting, `median_views` is computed strictly from posts **before** each cutoff date to prevent leakage.
