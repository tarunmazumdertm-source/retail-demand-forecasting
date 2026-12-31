# Retail Demand Forecasting

**Type:** Educational portfolio prototype | **Business owner:** Inventory planner / retail operations

**Independent AI-assisted portfolio prototype.** Uses fictional or synthetic data; not a deployed commercial system or a claim of prior client work.

## Business problem

Estimate tomorrow’s product demand to reduce overstock and stockouts.

## Data and scope

730 synthetic daily observations with promotions, weekly/annual seasonality and noise; known promo assumption.

## Architecture and implementation

HistGradientBoosting; lag and rolling features use only past observations; final 84 days evaluated chronologically against last-week same-day demand.

```
Daily sales → Lag features → Chronological split → Gradient boosting → Next-day forecast → Stock planner
```

Source: [demand_forecasting.py](demand_forecasting.py)

## Run

From this repository root (Python 3.10+):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run and test:

```bash
python run.py
python -m unittest -v
```

## Evaluation

One-day-ahead MAE 10.30 units vs 14.31 seasonal baseline; 28.0% lower MAE in the simulation. WAPE 8.33%.

These results reflect simulated inputs only, not a production benchmark.

## Decision support and limitations

Forecast supports replenishment decisions; safety stock, lead time and stock availability are not modeled.

## Path to production

Use SKU/store history, account for stockouts and scheduled promotions, compare rolling backtests, estimate service levels; not a multi-week forecast.

## Business impact and success measures

Track forecast MAE, stockouts, excess stock and working capital.

These are proposed business KPIs, not measured commercial outcomes.

## Evaluation artifact

See [sample-results.json](sample-results.json) for the actual offline demo output. Metrics reflect the generated data only.

## Optional interactive demo

```bash
pip install -r requirements-ui.txt
streamlit run app.py
```

The Streamlit interface is provided for local use and was not runtime-tested.

## Files

- `demand_forecasting.py`: model or workflow and synthetic fixtures
- `common.py`: shared helper functions
- `run.py`: standalone command-line demo
- `test_project.py`: automated validation
- `app.py`: optional Streamlit interface
- `sample-results.json`: reproducible offline evaluation
