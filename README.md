# Predicting Loan Repayment Difficulties

This repository contains an end-to-end predictive analytics pipeline for forecasting loan repayment difficulties. It brings together exploratory data analysis, feature engineering, model training and tuning, evaluation, and model explainability to produce actionable risk scores for loan applicants.

## Introduction

This project is a predictive analytics solution built to identify clients who are at elevated risk of experiencing payment difficulties. It is intended for data scientists and analysts who need a reproducible workflow to: perform detailed EDA, prepare data for modeling (including handling missing values and rare categorical levels), train and tune classifiers (for example XGBoost), and interpret model outputs using SHAP.

Key goals:
- Produce robust probability-based risk scores for loan repayment difficulties (binary target `TARGET`).
- Handle real-world issues such as class imbalance, missing data, and high-cardinality categorical variables.
- Provide reproducible artifacts and visualizations to support business decisions and model validation.

The work is organized into two Jupyter notebooks: `eda-case-study.ipynb` (exploratory data analysis) and `case.IPYNB` (feature engineering, modeling, evaluation, and explainability).

## Key Points
- Objective: Identify clients at elevated risk of payment difficulties using demographic, financial, employment, and credit bureau features.
- Data: Raw input expected as `Case_Data.csv` in the repo root. Cleaned artifacts are written to `processed_data/` and model outputs to `artifacts/`.
- Notebooks rely on standard ML/data-science Python libraries (listed below).

## Installation

Prerequisites:
- Python 3.8+
- Jupyter Notebook / JupyterLab

Install dependencies:

```powershell
pip install -r requirements.txt
```

Or install core packages:

```powershell
pip install scikit-learn imbalanced-learn pandas numpy matplotlib plotnine joblib seaborn category-encoders xgboost lightgbm shap
```

## How to Run

Open and run the notebooks in order:

```powershell
jupyter notebook eda-case-study.ipynb
jupyter notebook case.IPYNB
```

Run all cells sequentially. `eda-case-study.ipynb` produces the data exploration and diagnostic visualizations; `case.IPYNB` uses the cleaned output from Part 1 to fit preprocessors, train models, tune hyperparameters, and produce evaluation and explainability plots.

## Visualization Gallery (all labeled images)

All visualizations produced for this project are stored in the `images/` folder. Below are inline references to each image file (useful for README previews and documentation). If you replace images, keep the same filenames to preserve references.

- 01 — Target variable distribution

  ![01 - Target distribution](images/01-credit-and-loan-repayment-risk-chart-showing-payment-difficulties-vs-no-payment-difficulties-distribution-bar-plot-with-client-counts-and-percentages-displayed.png)

  Distribution of the `TARGET` variable showing the imbalance between clients with and without payment difficulties.

- 02 — Client income distribution (log-scale histogram)

  ![02 - Income distribution](images/02-distribution-of-client-income-log-scale-histogram-showing-moderate-income-majority-with-some-high-earners-visualizing-income-spread-and-client-frequency-in-fin.png)

  Distribution of client income (`AMT_INCOME_TOTAL`) on log-scale showing moderate-income majority with long tail of high earners. Reveals income spread and concentration patterns critical for feature engineering.

- 03 — Client income distribution (log-scale histogram) — Second view

  ![03 - Income distribution variant](images/03-distribution-of-client-income-log-scale-histogram-showing-moderate-income-majority-with-some-high-earners-visualizing-income-spread-and-client-frequency-in-fin.png)

  Alternative view of income distribution on log-scale showing consistent patterns of moderate clustering with outlier high earners. Used for understanding income transformation strategies.

- 04 — Income levels by payment difficulty (boxplot, log-scale)

  ![04 - Income vs payment difficulty](images/04-income-levels-by-payment-difficulty-status-boxplot-log-scale-showing-lower-income-clients-experiencing-higher-payment-difficulties-with-clear-separation-betwee.png)

  Boxplot comparing income levels across payment difficulty status on log-scale. Shows lower-income clients experience higher payment difficulties with clear separation and greater spread in lower-income groups.

- 05 — Age distribution by payment difficulty (histogram)

  ![05 - Age vs payment difficulty](images/05-age-distribution-by-payment-difficulty-status-histogram-showing-younger-clients-experiencing-higher-payment-difficulties-compared-to-older-clients-in-financial.png)

  Histogram showing age distribution split by payment difficulty status. Demonstrates younger clients experience higher payment difficulty rates compared to older clients — key demographic risk signal.

- 06 — Education level distribution (bar chart)

  ![06 - Education distribution](images/06-distribution-of-education-levels-bar-chart-showing-loan-applicants-academic-background-with-majority-secondary-education-followed-by-higher-education-and-minim.png)

  Bar chart showing distribution of education levels among loan applicants. Majority have secondary education, followed by higher education and minimal incomplete-higher categories — guides categorical encoding strategy.

- 07 — Payment status by education level (bar chart)

  ![07 - Payment status by education](images/07-payment-status-by-education-level-bar-chart-showing-percentage-of-clients-with-and-without-payment-difficulties-across-different-educational-attainment-groups-.png)

  Stacked bar chart showing percentage of clients with and without payment difficulties across different education levels. Reveals that payment difficulty rates vary by education attainment — education is predictive.

- 08 — Family status distribution (bar chart)

  ![08 - Family status distribution](images/08-family-status-distribution-bar-chart-showing-marital-status-breakdown-of-loan-applicants-including-married-single-civil-marriage-separated-and-widow-categories.png)

  Bar chart showing marital status breakdown of loan applicants including married, single, civil marriage, separated, and widow categories. Displays frequency distribution of family structure across applicant base.

- 09 — Payment status by family status (bar chart)

  ![09 - Payment status by family status](images/09-payment-status-by-family-status-bar-chart-showing-percentage-of-clients-with-and-without-payment-difficulties-across-married-single-civil-marriage-separated-an.png)

  Stacked bar chart showing percentage of clients with and without payment difficulties across marital status categories (married, single, civil marriage, separated, widow). Reveals family status risk differentiation.

- 10 — Payment difficulty rate by education level (bar chart)

  ![10 - Difficulty rate by education](images/10-payment-difficulty-rate-by-education-level-bar-chart-showing-percentage-of-clients-facing-repayment-problems-across-higher-education-incomplete-higher-academic.png)

  Bar chart showing percentage of clients facing repayment problems across education levels (higher education, incomplete higher, academic degree, etc.). Quantifies risk by educational attainment.

- 11 — Payment status by family status comparison (stacked bar chart)

  ![11 - Family status payment status](images/11-payment-status-by-family-status-comparison-chart-showing-percentage-of-clients-with-and-without-payment-difficulties-across-civil-marriage-married-separated-si.png)

  Comparison chart showing percentage of clients with and without payment difficulties across family statuses (civil marriage, married, separated, single, widow). Alternative view emphasizing risk distribution by marital status.

- 12 — Payment status by education level (stacked bar chart)

  ![12 - Education level payment status](images/12-payment-status-by-education-level-chart-showing-percentage-of-clients-with-and-without-payment-difficulties-across-academic-degree-higher-education-incomplete-.png)

  Stacked bar chart showing percentage of clients with and without payment difficulties across academic degree, higher education, incomplete higher, and lower-education categories. Emphasizes education as a key demographic risk factor. - 13 — Top occupation types by payment difficulty rate

  ![13 - Top occupation types](images/13-top-5-occupation-types-ranked-by-payment-difficulty-rate-showing-waiters-barmen-low-skill-laborers-drivers-cooking-staff-and-laborers-with-percentage-of-client.png)

  Top 5 occupation types ranked by payment difficulty rate — highlights higher risk in hospitality and several low-skill occupations. Implication: occupation grouping or targeted encoding can improve predictive power.

- 14 — Top 15 Random Forest feature importances (bar chart)

  ![14 - Feature importances](images/14-top-15-random-forest-feature-importances-showing-missing-indicators-ext-source-variables-education-levels-age-realty-car-ownership-and-occupation-impact-on-loa.png)

  Bar chart ranking the top 15 features by importance from a Random Forest model. Highlights missing indicators, external source scores, education levels, age, realty/car ownership, and occupation as most predictive factors.

 - 15 — ROC curve (Random Forest) — AUC ≈ 0.739

  ![15 - ROC curve](images/15-roc-curve-random-forest-model-showing-true-positive-rate-vs-false-positive-rate-with-baseline-diagonal-and-overall-auc-score-of-0-739-performance.png)

  ROC curve for the Random Forest model on the test set (AUC ≈ 0.739). Implication: the model has reasonable discrimination; consider tuning or ensembling to improve further.

- 16 — SHAP summary plot (dot plot)

  ![16 - SHAP summary](images/16-shap-summary-plot-top-features-valid-sample-ext-source-variables-credit-amount-age-employment-years-influence-model-output-feature-importance-visualization.png.png)

  SHAP (SHapley Additive exPlanations) summary plot showing top features on validation sample. Displays how external source variables, credit amount, age, and employment years influence model output — reveals feature impact direction.

- 17 — Mean SHAP feature importance (bar plot)

  ![17 - Mean SHAP importance](images/17-mean-shap-feature-importance-barplot-valid-sample-ext-source-credit-amount-income-employment-years-model-interpretation-global-feature-impact-visualization.png.png)

  Mean SHAP feature importance bar plot on validation sample. Ranks external source scores, credit amount, income, and employment years by their average absolute impact on model predictions — global feature importance.

- 18 — Model comparison: AUC, ROC curves, performance summary (dashboard)

  ![18 - Model comparison dashboard](images/18-model-auc-comparison-roc-curves-performance-summary-test-set-xgboost-logistic-regression-decision-tree-classifier-ranking-visualization-dashboard.png.png)

  Comprehensive dashboard comparing model performance across XGBoost, Logistic Regression, Decision Tree classifiers on test set. Includes AUC comparisons, ROC curves, and performance ranking visualization — guides model selection.

## Visualization Insights

Below are concise insights and implications derived from the visualizations (useful for stakeholders and for guiding next modeling steps).

- 01 — Target distribution
  - Insight: The outcome (`TARGET`) is highly imbalanced (few positive cases). Implication: use stratified sampling, class-weighted losses, and consider precision-recall metrics and resampling (SMOTE) during training.

- 02 & 03 — Income distribution (log-scale)
  - Insight: `AMT_INCOME_TOTAL` is right-skewed with a large group of moderate incomes and a long tail of high incomes. Implication: apply log-transformations or winsorization and consider income buckets for stability.

- 04 — Income levels by payment difficulty (boxplot)
  - Insight: Lower-income groups show higher payment difficulty rates and greater spread in credit/annuity ratios. Implication: include income-to-credit and annuity ratios as engineered features and consider targeted interventions for lower-income applicants.

- 05 — Age distribution by payment difficulty
  - Insight: Younger applicants have a higher incidence of payment difficulties. Implication: include age (or age bins) and interaction terms with employment stability in the model.

- 06 — Education-level distribution
  - Insight: Majority of applicants hold secondary education; other categories have smaller counts. Implication: treat low-frequency education categories carefully (rare-binning) and/or use target encoding.

- 07, 10 & 12 — Payment status by education level / difficulty rate by education
  - Insight: Payment difficulty rates vary across education levels — some lower-education groups show elevated risk. Implication: education is predictive and useful as a demographic risk indicator after proper encoding.

- 08, 09 & 11 — Family / marital status distributions and payment status comparisons
  - Insight: Marital/family status segments show different risk profiles. Implication: add family-status derived flags or combine with dependents/cnt features to capture household risk.

- 13 — Top occupation types by payment difficulty rate
  - Insight: Certain occupations (e.g., hospitality, low-skill laborers, drivers) exhibit higher difficulty rates. Implication: occupation is high value for segmentation — but handle high-cardinality with rare-binning or grouped categories.

- 14 — Top 15 Random Forest feature importances
  - Insight: External scores (`EXT_SOURCE_*`), missing indicators, age/education, asset ownership (realty/car), and occupation strongly influence predictions. Implication: preserve these features, create interaction/ratio features, and ensure missingness is encoded.

- 15 — ROC curve (Random Forest) — AUC ≈ 0.739
  - Insight: A tree-based model achieves reasonable discrimination (AUC ~0.74). Implication: tuning boosting models (XGBoost/LightGBM) and ensembling may further improve performance.

- 16 & 17 — SHAP summary and mean SHAP importance
  - Insight: SHAP confirms global feature importance found by tree importances (EXT_SOURCE, credit/income features, age, employment). Implication: SHAP validates feature selection and helps identify directionality for interventions (e.g., higher EXT_SOURCE reduces risk).

- 18 — Model comparison dashboard (AUCs, ROC curves)
  - Insight: Multiple models are compared; the dashboard highlights the best-performing model and relative gaps. Implication: choose the best model by AUC and AUPRC, then calibrate probabilities and create operational thresholds aligned to business cost/benefit.

Suggested next actions based on visuals:
- Add log or power transforms for skewed continuous features (income, credit). 
- Engineer ratio features: `credit/income`, `annuity/credit`, `annuity/income`.
- Use rare-binning or target encoding for high-cardinality categorical fields (occupation, organization type).
- Use SHAP to validate feature interactions and to produce per-client explainability reports for model governance.
- Calibrate the final model's probabilities (Platt or isotonic) before deploying thresholds tied to business metrics.


## Code Overview

Top-level files:

```
case.IPYNB            # Part 2: preprocessing, modeling, tuning, SHAP
eda-case-study.IPYNB  # Part 1: data exploration and diagnostics
images/               # All visualization outputs (01-image.png → 18-image.png)
processed_data/       # Cleaned datasets and metadata
artifacts/            # Trained models and evaluation outputs
```

Key pipeline steps (high level):

- Load raw data and run EDA in `eda-case-study.ipynb`.
- Save cleaned data and metadata to `processed_data/`.
- In `case.IPYNB`, perform train/valid/test split (stratified), fit preprocessors on train-only data, encode and scale features, then train and tune models (XGBoost, DecisionTree, LogisticRegression, etc.).
- Use SHAP for explainability and save figures to `images/`.

Important configuration values are declared at the top of the notebooks (e.g., `TARGET`, `RARE_THRESHOLD`, `HIGH_CARDINALITY`, random seed).

## Images Folder

All images used by this README are located in `images/`. To update any visualization in the README, replace the corresponding file in `images/` and keep the same filename.

## Requirements

See `requirements.txt` for the exact package versions used by the notebooks.


