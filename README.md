# Steam Indie Retention Forecaster

Downstream ML pipeline + dashboard for Chapter 3. Scraping and raw-data cleaning are
out of scope: upload the pre-cleaned `steam_indie_dataset.csv`, or use the built-in
synthetic generator to test immediately.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Files
- `core.py` - pipeline: synthetic data, genre-median tiers, H1/H2/H3 features, targets
  (log M6, survival T/delta, stagnancy t*), XGBoost/LightGBM/RF/MLP, KM/CoxPH/RSF,
  metrics (MAE, RMSE, MAPE, A%, dA%, C-index, IBS), prescriptive rule engine, batch scoring.
- `app.py` - Streamlit UI with the four tabs from section 3.7.
- `glossary.py` - plain-language glossary shown at the bottom of every tab.

## CSV schema
app_id, game_name, genre, m1_ccu..m6_ccu, price_usd, dlc_count, update_count,
positive_review_pct, has_bug_keywords
genre must be one of: Action_Roguelike, RPG_Tactical, Simulation_Strategy,
Platformer_Puzzle, Casual_Sandbox. Batch scoring (Tab 4) only needs months 1-3.

## Notes
- Tier = M1 >= genre median (medians learned from the loaded dataset).
- Cox/RSF covariates use data available by Month 3 (log M1, tier, genre, price, DLC,
  updates, review %, bug flag, delta%1->3, deceleration); continuous ones are z-scored,
  so hazard ratios are per +1 SD.
- Synthetic data is for testing the app only; its metrics say nothing about real Steam games.

## Strategy advisor (Tab 4)
The four trigger rules and their headline actions are exactly those in section 3.5.3.
For every result the advisor adds: a health check against genre medians (traffic lights),
a step-by-step plan with timing, what to track, a goal, and an "also worth checking" list
(accelerating decline, low reviews, no updates, price above genre median, survival risk).
The extra signals never change which spec rule fired.