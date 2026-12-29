# Indian Corporate Financial Early Warning System

## Project Overview

An academic research prototype that screens Indian listed companies
for financial distress using historical financial statements,
financial ratios, qualitative warning indicators, a transparent
rule-based Early Warning System (EWS), and machine learning.

## Dataset

- 10 distressed Indian listed companies.
- 30 non-distressed peer companies.
- 3 annual observations per company.
- 120 company-year observations.
- 30 distressed observations and 90 peer observations.

The peer label means that a company is outside the selected distressed/CIRP
sample. It does not guarantee that the company was financially healthy.

## Methodology

1. Financial data collection and standardization.
2. Financial ratio construction.
3. Missingness and outlier audits.
4. Rule-based EWS risk scoring.
5. Company-grouped model evaluation.
6. Logistic Regression and Random Forest comparison.
7. Alert-capacity and expected-loss analysis.
8. Feature importance and robustness testing.

## Main Machine Learning Result

Repeated five-seed, five-fold company-grouped cross-validation:

- Random Forest mean PR-AUC: 0.8507.
- Random Forest mean recall at 20% alert capacity: 70%.
- Mean expected loss: 61.
- Seven distressed companies were detected in all five runs.

Expected loss was calculated as:

    Expected Loss = 20 * False Negatives + False Positives

These results are internal cross-validation estimates, not independent
external validation.

## Dashboard

Run locally:

    pip install -r requirements.txt
    streamlit run app.py

## Project Structure

- app.py: Streamlit dashboard.
- requirements.txt: Python dependencies.
- data/raw/: Original and combined source datasets.
- data/processed/: Processed and risk-scored datasets.
- data/peer_companies/: Peer-company CSV files.
- reports/: Evaluation outputs, audits and model results.

## Limitations

- Small sample: 40 companies, including 10 distressed companies.
- Inconsistent standalone/consolidated statement basis.
- Missing qualitative variables and publication dates.
- No independent external validation.
- The rule-based EWS score is not a calibrated probability.
- ML scores are research ranking scores, not default probabilities.
- Historical association does not establish causality.

## Intended Use

Academic research and demonstration only. Not intended to be the sole
basis for investment, lending, credit or regulatory decisions.
