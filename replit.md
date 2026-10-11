# Ball Insight

A Gradio web app that predicts a Major League Baseball player's next-season
salary from their current-season stats, using a pre-trained scikit-learn
linear regression model.

## What's in the bundle

- `salary_model.joblib` — trained `LinearRegression` model (predicts log10 salary)
- `scaler.joblib` — `MinMaxScaler` fit on the 23 training features
- `feature_columns.json` — exact feature order the model expects
- `player_data.csv` — ~10k real historical player-seasons (1984–2015), used for
  quick-try examples, model accuracy comparisons, and career trend charts
- `helpers.py` — `predict_salary()`, the canonical scale → predict → 10** pipeline
- `model_setup.py` — resolves file paths (also supports Hugging Face Hub downloads,
  unused here since everything fits locally)

## App structure

- `app.py` — the whole Gradio app (single file), three tabs:
  1. **Predict Salary** — pick a player ID and season or set your own stat sliders,
     get a projected salary + a confidence band derived from the model's actual
     residual spread on historical data (R² ≈ 0.61).
  2. **Model Accuracy Check** — compares the model's prediction against a real
     player's actual signed salary for any historical season; choose a player ID
     first to filter the available seasons.
  3. **Career Trend** — salary vs. slugging percentage over a player's career.

## Running it

- Dev/production: `python app.py` (bound to `0.0.0.0` and `$PORT`, defaulting to 5000)
- Workflow "Start application" runs this command and is the entry point Replit's
  preview/deployment use — no separate frontend/backend split.
- Dependencies are pinned in `requirements.txt`; note `scikit-learn==1.6.1` is
  required to match the version the model/scaler were pickled with — a newer
  scikit-learn fails to unpickle them cleanly.

## Notes

- The original build prompt mentioned predicting "how well a player will
  perform next season" as a second capability, but the bundle only ships one
  model (salary). The Career Trend tab covers the performance angle using the
  real historical data instead of inventing a second model.
