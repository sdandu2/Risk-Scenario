# Counterfactual Financial Scenario Generation Using Conditional Diffusion Models

This repository contains the code and artifacts for **Counterfactual Financial Scenario Generation Using Conditional Diffusion Models**, a multi-asset financial scenario generation system designed for risk analysis, stress testing, and counterfactual market simulation.

The project generates 30-day return scenarios for a five-asset universe:

| Asset Channel | Market Role |
|---|---|
| SPY | Broad U.S. equity exposure |
| QQQ | Growth / technology equity exposure |
| GC | Gold futures / safe-haven and inflation-sensitive exposure |
| CL | Crude oil futures / energy and supply-shock exposure |
| ZN | 10-year Treasury futures / rate-sensitive exposure |

The system combines release-aware macroeconomic data preparation, market-state feature engineering, rolling-window construction, conditional diffusion modeling, risk-signature evaluation, retrieval-guided generation, calibration, baseline comparison, and historical backtesting.

---

## Project Goal

The goal of this project is not to predict one exact future market path.

Instead, the system generates a distribution of plausible future market paths under different macroeconomic and risk conditions. This allows the user to evaluate questions such as:

- What could happen under higher volatility?
- What could happen under larger drawdown risk?
- What could happen when downside probability increases?
- What could happen when cross-asset correlations become stronger?
- How do generated scenarios compare against historical outcomes?

The final system evaluates generated paths using financial scenario-generation metrics rather than only neural-network training loss.

---

## Main Contributions

This project contributes an end-to-end financial scenario generation pipeline with the following components:

1. **Release-aware macroeconomic conditioning**

   Macro features are handled in a way that reduces lookahead bias by avoiding unrealistic use of information before it would have been available.

2. **Multi-asset rolling-window dataset**

   Historical asset prices are converted into aligned daily log-return windows across SPY, QQQ, GC, CL, and ZN.

3. **Risk-signature controlled generation**

   Generated scenarios are evaluated against risk signatures such as realized volatility, downside semivolatility, maximum drawdown, tail quantiles, downside probability, and average absolute correlation.

4. **Conditional diffusion modeling**

   The model uses a DDPM-style denoising framework to learn realistic financial path distributions.

5. **Retrieval-guided scenario generation**

   Historically similar windows are used as market-manifold anchors, and the model adjusts them toward requested counterfactual risk states.

6. **Model-agnostic evaluation**

   The project compares DDPM-based models against GBM Monte Carlo, historical bootstrap, Macro-VAE-style, and CoFinDiff-style baselines using the same financial metrics.

---

## Repository Structure

```text
finance-ui/
│
├── counterfactual_data_build/
│   ├── processed/
│   │   ├── macro/
│   │   ├── market/
│   │   ├── aligned/
│   │   └── windows/
│   │
│   └── outputs/
│       ├── tables/
│       ├── checkpoints/
│       ├── generated_samples/
│       ├── figures/
│       └── live_counterfactuals/
│
├── executed_notebooks/
│
├── release_aware_macro_loader.ipynb
├── market_state_and_alignment_builder.ipynb
├── training_prep_for_upgraded_ddpm.ipynb
├── retrain_upgraded_ddpm.ipynb
├── evaluate_upgraded_ddpm.ipynb
├── live_counterfactual_lab_v1.ipynb
│
├── pipeline_preflight_check.py
├── run_counterfactual_pipeline.py
├── counterfactual_pipeline_requirements.txt
│
├── dataset_spec_v1.json
├── scenario_definitions_v1.csv
├── ablation_matrix_v1.csv
│
├── counterfactual_pipeline_runbook.md
├── counterfactual_system_blueprint.md
│
├── package.json
├── src/
└── public/
```

---

## Reproducibility Overview

The project can be reproduced in two ways:

| Mode | Purpose |
|---|---|
| Full pipeline run | Rebuilds the dataset, retrains the model, evaluates outputs, and creates final artifacts |
| Partial pipeline run | Starts or stops at a specific notebook to reproduce only part of the workflow |

The full pipeline executes the notebooks in this order:

```text
1. release_aware_macro_loader.ipynb
2. market_state_and_alignment_builder.ipynb
3. training_prep_for_upgraded_ddpm.ipynb
4. retrain_upgraded_ddpm.ipynb
5. evaluate_upgraded_ddpm.ipynb
6. live_counterfactual_lab_v1.ipynb
```

---

## Environment Setup

### 1. Clone the repository

```powershell
git clone https://github.com/sdandu2/Risk-Scenario.git
cd Risk-Scenario\finance-ui
```

### 2. Create a Python virtual environment

```powershell
py -m venv .venv
.venv\Scripts\activate
```

### 3. Upgrade pip

```powershell
py -m pip install --upgrade pip
```

### 4. Install Python dependencies

```powershell
py -m pip install -r counterfactual_pipeline_requirements.txt
```

The main Python dependencies include:

```text
numpy
pandas
matplotlib
scipy
scikit-learn
torch
yfinance
requests
ipython
nbformat
nbclient
```

### 5. Optional: set FRED API key

The project can run without a FRED API key, but setting one enables better macroeconomic data access where supported.

```powershell
$env:FRED_API_KEY="your_key_here"
```

If `FRED_API_KEY` is not provided, the macro loader should fall back to release-lag approximation behavior.

---

## Preflight Check

Before running the full pipeline, validate the workspace:

```powershell
py -u pipeline_preflight_check.py
```

If the machine does not have external network access, use:

```powershell
py -u pipeline_preflight_check.py --skip-network
```

The preflight check verifies:

- Required files exist
- Required Python packages are installed
- Output directories can be created
- FRED and Yahoo Finance endpoints are reachable, unless network checks are skipped

Expected output directories include:

```text
counterfactual_data_build/processed/macro/
counterfactual_data_build/processed/market/
counterfactual_data_build/processed/aligned/
counterfactual_data_build/processed/windows/
counterfactual_data_build/outputs/tables/
counterfactual_data_build/outputs/checkpoints/
counterfactual_data_build/outputs/generated_samples/
counterfactual_data_build/outputs/figures/
counterfactual_data_build/outputs/live_counterfactuals/
executed_notebooks/
```

---

## Full Reproduction Run

To execute the full notebook pipeline:

```powershell
py -u run_counterfactual_pipeline.py
```

This will run the notebooks in the required order and save executed notebook copies to:

```text
executed_notebooks/
```

Generated data, model outputs, tables, figures, and checkpoints will be saved under:

```text
counterfactual_data_build/
```

---

## Partial Reproduction Runs

To start at a specific notebook:

```powershell
py -u run_counterfactual_pipeline.py --start-at training_prep_for_upgraded_ddpm.ipynb
```

To stop after a specific notebook:

```powershell
py -u run_counterfactual_pipeline.py --stop-after retrain_upgraded_ddpm.ipynb
```

To run only the evaluation stage after a checkpoint already exists:

```powershell
py -u run_counterfactual_pipeline.py --start-at evaluate_upgraded_ddpm.ipynb --stop-after evaluate_upgraded_ddpm.ipynb
```

---

## Expected Pipeline Outputs

After a successful run, the project should produce artifacts similar to the following:

```text
counterfactual_data_build/
│
├── processed/
│   ├── macro/
│   ├── market/
│   ├── aligned/
│   └── windows/
│
└── outputs/
    ├── tables/
    │   ├── model comparison tables
    │   ├── risk-signature error tables
    │   ├── backtest result tables
    │   └── configuration files
    │
    ├── checkpoints/
    │   └── trained DDPM checkpoint files
    │
    ├── generated_samples/
    │   └── generated scenario arrays
    │
    ├── figures/
    │   ├── baseline comparison scorecards
    │   ├── risk accuracy versus coverage plots
    │   ├── VaR backtest plots
    │   ├── risk-component heatmaps
    │   ├── correlation realism plots
    │   ├── terminal return distribution plots
    │   └── historical backtest figures
    │
    └── live_counterfactuals/
        └── scenario-lab outputs
```

---

## Model and Evaluation Summary

The project evaluates several model families:

| Model Family | Purpose |
|---|---|
| v7.1 Diversified Retrieval | Final balanced model for realism, coverage, correlation, and diversity |
| v7.1 Risk-Control Hybrid | Stronger direct risk-signature matching |
| GBM Monte Carlo | Simple stochastic simulation baseline |
| Historical Bootstrap | Historical reuse baseline |
| Macro-VAE-style Baseline | Latent generative baseline |
| CoFinDiff-style Baseline | Diffusion-inspired comparison baseline |

The final comparison is based on financial scenario behavior, not just internal model loss.

Evaluation categories include:

| Metric Group | Representative Metrics |
|---|---|
| Risk control | Risk-signature MSE, component MSE |
| Scenario coverage | 5-95% coverage, 25-75% coverage, terminal coverage |
| VaR calibration | 1% and 5% VaR breach rates |
| Distribution realism | Wasserstein distance, volatility error, terminal return overlap |
| Cross-asset realism | Correlation Frobenius distance, average absolute correlation error |
| Diversity / copying risk | Pairwise path RMSE, nearest-train distance, copying-risk ratio |

---

## Financial Risk Signatures

Each generated path is evaluated using risk-signature components:

| Risk Component | Meaning |
|---|---|
| Realized volatility | Overall volatility across the 30-day path |
| Downside semivolatility | Volatility contributed by negative returns |
| Maximum drawdown | Largest peak-to-trough decline |
| q01 / q05 return | Lower-tail return quantiles |
| q95 / q99 return | Upper-tail return quantiles |
| Downside probability | Frequency of downside movement |
| Average absolute correlation | Strength of cross-asset co-movement |

These metrics are used because a useful financial scenario generator must produce paths that are not only visually realistic, but also financially meaningful.

---

## How to Verify Reproducibility

A successful reproduction should show the following:

1. Preflight passes without missing files or packages.
2. The notebook pipeline runs in the expected order.
3. Executed notebooks are saved under `executed_notebooks/`.
4. Processed datasets are created under `counterfactual_data_build/processed/`.
5. Model checkpoints are saved under `counterfactual_data_build/outputs/checkpoints/`.
6. Evaluation tables are saved under `counterfactual_data_build/outputs/tables/`.
7. Final figures are saved under `counterfactual_data_build/outputs/figures/`.

---

## Common Issues

### Missing FRED API key

This is not fatal. The pipeline should still run using fallback macro release-lag logic.

```powershell
$env:FRED_API_KEY="your_key_here"
```

### Yahoo Finance or FRED download errors

These are usually caused by temporary network, firewall, VPN, or provider issues. Re-run the failing notebook after checking connectivity.

### Missing notebook execution packages

Install the notebook execution dependencies:

```powershell
py -m pip install nbformat nbclient jupyter ipykernel
```

### Long model training time

The retraining notebook is the heaviest step. For a quicker smoke test, reduce:

```text
max_epochs
sample_preview_windows
generated_paths
```

### Existing outputs causing confusion

To force a cleaner rerun, move or delete old generated folders:

```text
counterfactual_data_build/outputs/
executed_notebooks/
```

---

## Recommended First Run Strategy

For a first-time user or grader, the safest approach is:

```powershell
py -u pipeline_preflight_check.py --skip-network
py -u run_counterfactual_pipeline.py --stop-after training_prep_for_upgraded_ddpm.ipynb
```

Then inspect the created processed data and window shapes.

After that, run the full model training and evaluation:

```powershell
py -u run_counterfactual_pipeline.py --start-at retrain_upgraded_ddpm.ipynb
```

This avoids waiting on model training before confirming that the data pipeline works.

---

## Source Code and Artifacts

The source code, notebooks, configuration files, and project artifacts are included in this repository.

Important files:

```text
pipeline_preflight_check.py
run_counterfactual_pipeline.py
counterfactual_pipeline_requirements.txt
counterfactual_pipeline_runbook.md
dataset_spec_v1.json
scenario_definitions_v1.csv
ablation_matrix_v1.csv
release_aware_macro_loader.ipynb
market_state_and_alignment_builder.ipynb
training_prep_for_upgraded_ddpm.ipynb
retrain_upgraded_ddpm.ipynb
evaluate_upgraded_ddpm.ipynb
live_counterfactual_lab_v1.ipynb
```

Project repository:

```text
https://github.com/sdandu2/Risk-Scenario
```

---

## Final Notes

This project is a research prototype for financial scenario generation and decision support. It is not a production trading system and should not be interpreted as financial advice.

The main technical takeaway is that diffusion-based models can generate realistic and controllable financial scenarios, but downside probability, tail behavior, and cross-asset correlation remain challenging risk targets that require further model improvement.
