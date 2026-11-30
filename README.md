# Crypto Market Surveillance Demo

A Python pipeline that simulates a crypto exchange, plants known manipulation patterns in the data, and catches them with 14 surveillance rules plus unsupervised ML scoring, with a Jupyter notebook for alert triage.

## What it does and why

Exchange surveillance teams need to detect abuse such as wash trading, spoofing, pump & dump and front-running. Building and testing detection logic against live order flow is slow and hard to verify, because you rarely know which activity was actually abusive. This project generates a **fully synthetic venue**: realistic background trading plus scripted manipulation scenarios. The detectors then run against data where the abuse is known, so you can see what each rule catches.

One run of the pipeline:

1. **Generates synthetic data** (deterministic seeds): 60 accounts, ~3,500 trades plus injected scenario trades, orders, and a position snapshot across 5 assets (`BTC-USD`, `ETH-USD`, `SOL-USD`, `XRP-USD`, `ALT-USD`) and 3 venues.
2. **Injects manipulation scenarios**: wash trades, ping-pong bursts, pump & dump, front-running, account-deviation bursts, spoofing orders, order-message bursts, cross-venue price divergence and coordinated (collusion) sequences. Accounts carry device fingerprints and IP subnets so shared-infrastructure clusters can be modelled.
3. **Scores accounts with ML**: two unsupervised detectors on an engineered per-account feature matrix (IsolationForest, and distance to the nearest KMeans centroid).
4. **Runs the rule deck** and turns hits into `Alert` records (rule, severity, accounts, description, metadata, event time).
5. **Persists results**: alerts go to SQLite, and every table goes to CSV under `data/`.
6. **Notebook** loads the artifacts (or runs the engine if they are missing) for charts and a case-management widget.

## Surveillance rules

All 14 are in `surveillance_rules.py` and called from `run_all_rules`. The defaults below are the function parameters.

| Rule | Flags when… |
|---|---|
| Self-trade (wash trading) | buyer and seller account are the same |
| Ping-pong loops | the same two accounts trade with each other ≥ 6 times within 120 s |
| Extreme price moves | trade price is ≥ 4.5σ from the asset's rolling (80-trade) mean |
| Volume spike | an account's 2 h notional is ≥ 4× its 12 h rolling baseline |
| Account profile deviation | an account's 3 h notional is ≥ 12× its stored baseline (min $250k) |
| Position concentration | an account holds ≥ 20% of an asset's float with ≥ $1M exposure |
| Cross-market divergence | 5-min venue prices for an asset differ by ≥ 2% |
| Network collusion | ≥ 3 accounts sharing an IP subnet or device push the same asset and direction within 60 s |
| ML behavioral anomaly | top-5 accounts flagged by each ML detector |
| Spoofing | large order (≥ 350) canceled within 10 s |
| Message-rate spike | ≥ 45 order messages from one account in 1 min |
| Cancel-to-fill surge | cancel/fill ratio ≥ 6 with ≥ 20 messages in 30 min |
| Multi-level layering | ≥ 4 canceled orders stacked at stepped price levels within 90 s |
| Front-running | an account enters ≤ 45 s before a large print and exits within 90 s for ≥ 25 bps |

## Architecture

```mermaid
flowchart LR
    G[data_generator.py<br/>synthetic accounts, trades,<br/>orders, positions + injected scenarios]
    ML[ml_utils.py<br/>IsolationForest +<br/>KMeans distance]
    R[surveillance_rules.py<br/>14 rules → Alert]
    E[engine.py<br/>SurveillanceEngine]
    DB[(data/alerts.sqlite)]
    CSV[data/*.csv]
    NB[notebooks/<br/>surveillance_dashboard.ipynb]
    CLI[main.py CLI] --> E
    E --> G
    G --> ML
    G --> R
    ML --> R
    E -->|persistence.py| DB
    E --> CSV
    CSV --> NB
    NB -. runs engine if CSVs missing .-> E
```

- **`SurveillanceEngine.run()`** generates the dataset, computes ML scores, runs all rules, writes alerts to SQLite through `AlertStore`, and (unless `--no-write` is set) writes the CSV artifacts.
- **CLI** (`python -m market_surveillance.main`) prints a JSON summary of row and alert counts.
- **Notebook**: dataset snapshot, float-share leaders, shared-IP clusters, price curves by asset, aggressor-volume leaders, order-book imbalance, cross-venue spreads, ML anomaly leaderboard, and an `ipywidgets` panel to filter alerts and set status and notes.

## Tech stack

Python 3.10+ · pandas · NumPy · scikit-learn · SQLite (stdlib `sqlite3`) · Plotly · Jupyter + ipywidgets · setuptools packaging, `uv` for environments

## Running locally

No API keys or environment variables are required.

```bash
# 1. Create an environment and install (Python 3.10+)
uv python install 3.10          # once per machine
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -e .

# 2. Run the pipeline (writes to ./data relative to the current directory)
python -m market_surveillance.main
python -m market_surveillance.main --no-write   # skip CSV artifacts (SQLite alerts are still written)

# 3. Explore the notebook
jupyter notebook notebooks/surveillance_dashboard.ipynb
```

Run step 2 from the repo root so the notebook finds `data/`. A plain `pip install -e .` in any virtualenv also works.

**Tests:** the repository has no automated test suite yet.

## Project structure

```
.
├── data/                          # generated on run (git-ignored)
│   ├── accounts.csv  trades.csv  orders.csv  positions.csv
│   ├── ml_scores.csv  alerts_snapshot.csv
│   └── alerts.sqlite
├── notebooks/
│   └── surveillance_dashboard.ipynb
├── src/market_surveillance/
│   ├── data_generator.py          # synthetic data + scenario injectors
│   ├── ml_utils.py                # feature matrix + IsolationForest / KMeans scoring
│   ├── surveillance_rules.py      # Alert model + 14 detection rules
│   ├── persistence.py             # SQLite AlertStore
│   ├── engine.py                  # orchestration + artifact writes
│   ├── main.py / __main__.py      # CLI entrypoint
│   └── __init__.py
└── pyproject.toml
```

## Limitations and next steps

- **Synthetic data only**: no connectors to real exchange feeds or market-data APIs.
- **Untuned thresholds**: with the defaults, the volume-spike rule produces most of the alerts, and some rules may not fire on a given dataset. Thresholds need calibrating against the injected scenarios, ideally with per-rule precision/recall measured against the known injections.
- **Batch, not streaming**: each run regenerates the whole dataset and processes it in memory with pandas.
- **Alerts accumulate**: every run appends to `alerts.sqlite` with no de-duplication or run ID.
- **Case management is session-only**: notebook statuses and notes are kept in memory and are not saved.
- **No tests or CI**: unit tests for each rule against small fixture datasets would be the natural first addition.

### Extending

- Add a rule function in `surveillance_rules.py` and register it in `run_all_rules`.
- Add scenario injectors in `data_generator.py` to test new behaviours.
- Add ML detectors in `ml_utils.py` (each returns rows tagged with a `detector` name, which flow through to alerts and the notebook leaderboard).
