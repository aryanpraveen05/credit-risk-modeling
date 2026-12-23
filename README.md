# Credit Risk Modeling and Loan Default Prediction

## Project Overview

This project develops an interpretable credit risk model
using logistic regression to estimate the probability
of loan default from historical LendingClub data.

The project covers the end-to-end modeling lifecycle,
including data preparation, exploratory analysis,
feature engineering, model development, temporal
validation, probability calibration and individual
prediction explainability.

## Dataset

- Source: LendingClub Loan Data, 2007–2020 Q3
- Original records: 2,925,493
- Original variables: 142
- Final modeling population: 913,071 loans
- Model predictors: 13
- Observed default rate: 14.69%

[Original Kaggle Dataset](https://www.kaggle.com/datasets/ethon0426/lending-club-20072020q1)

## Methodology

1. Defined default and non-default loan outcomes.
2. Restricted the population to sufficiently mature
   36-month loans originated between 2012 and 2016.
3. Selected origination-time predictors to reduce
   data leakage.
4. Cleaned missing and invalid values and engineered
   credit history length.
5. Applied chronological training, validation and
   testing splits.
6. Developed a logistic regression model using
   numerical and categorical preprocessing pipelines.
7. Evaluated discrimination using ROC-AUC and KS.
8. Applied intercept recalibration to address changes
   in observed default rates.
9. Explained individual predictions using model
   coefficients and feature contributions.

## Model Results

| Metric | Training | Validation | Testing |
|---|---:|---:|---:|
| ROC-AUC | 0.6499 | 0.6559 | 0.6485 |
| KS Statistic | 0.2173 | 0.2263 | 0.2137 |
| Records | 306,462 | 283,173 | 323,436 |

### Test-Set Calibration

| Metric | Original | Recalibrated |
|---|---:|---:|
| Actual default rate | 15.88% | 15.88% |
| Mean predicted probability | 13.15% | 14.76% |
| Brier score | 0.1296 | 0.1289 |

Recalibration reduced the aggregate probability gap
from 2.73 to 1.12 percentage points without changing
model discrimination.

## Model Explainability

The project interprets logistic regression coefficients
through odds ratios and explains individual predictions
through feature-level log-odds contributions.

Individual explanations are mathematically verified
against the model's direct probability estimates.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- Jupyter Notebook

## Reproducing the Project

1. Download the original dataset from Kaggle.
2. Create a folder named `Data` in the project directory.
3. Extract and place the original loan dataset inside
   the `Data` folder.
4. Set up Python 3.14 and install the dependencies listed
   in `requirements.txt`.
5. Open `credit_risk_model.ipynb` and run all cells in order.

The raw dataset is excluded from this repository due
to its size.

## Limitations

The model demonstrates modest predictive discrimination
and continues to underestimate default risk on average.

It is based on historical approved loans and retrospective
repayment outcomes, limiting its applicability to new
applicant populations.

The model has not undergone comprehensive fairness,
regulatory or production validation. It is intended
for educational and analytical purposes only.

## Author

Aryan Praveen