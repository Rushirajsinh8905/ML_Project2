# Bank Term-Deposit Subscription Prediction

AIT511 Machine Learning - Project II (problem 3.2). Predicts whether a bank client will subscribe to a term deposit
before the call is made, using the UCI Bank Marketing data.

## Dataset (not included - please download)
- Source: UCI Machine Learning Repository, *Bank Marketing* - https://archive.ics.uci.edu/dataset/222/bank+marketing
  (DOI https://doi.org/10.24432/C5K306, licence CC BY 4.0)
- Download **bank-additional.zip** and extract **bank-additional-full.csv** (41,188 rows, 20 inputs + target `y`, `;` separated).
- Put the file at `data/bank-additional-full.csv`.
- Citation: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository.
  Paper: Moro, Cortez & Rita (2014), "A data-driven approach to predict the success of bank telemarketing", Decision Support Systems 62:22-31.
- Fill in for the report: access date, file name, rows and columns you see after loading.

## Project structure
```
bank_utils.py     shared feature engineering + preprocessing pipeline (used by training AND the app)
ml_project.py     EDA, split, PCA/K-Means/GMM, model tuning, evaluation, saves model + figures
app.py            Streamlit application
requirements.txt  Python dependencies
data/             put bank-additional-full.csv here (not redistributed)
outputs/          created by ml_project.py: best_model.joblib, metadata.json, model_comparison.csv, figures/
```

## How to run
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python ml_project.py --data data/bank-additional-full.csv     # trains + saves everything in outputs/
streamlit run app.py                                          # opens the app in the browser
```
`python ml_project.py --data data/bank-additional-full.csv --fast` runs a quick smoke test on a 6,000-row sample.
Run the full version for your results; the smoke test numbers are not meaningful.

## Method summary
- **Leakage:** `duration` (call length) is dropped - it is only known after the call.
- **Cleaning:** duplicate rows removed; `unknown` kept as its own category; `pdays=999` converted to a `prev_contacted` flag.
- **Features:** `prev_contacted`, `pdays_clean`, `campaign_log`, `age_group`; scaling + one-hot encoding. All inside a scikit-learn Pipeline, so everything is fitted on training data only.
- **Validation:** 15% stratified test set held out; 5-fold stratified CV on the remaining 85% for tuning and model selection; threshold tuned on out-of-fold predictions. An additional source-order holdout is reported as a robustness comparison.
- **Models:** majority baseline, Logistic Regression (L2, L1, L2+PCA), Gaussian Naive Bayes, LDA, Decision Tree, Random Forest, Gradient Boosting, Neural Network (MLP), SVC (trained on a stratified subsample because kernel SVM is slow).
- **Unsupervised:** PCA (variance curve, 2-D projection), K-Means (elbow, silhouette, subscription rate per cluster), GMM (BIC).
- **Metrics:** PR-AUC primary (class imbalance), plus ROC-AUC, F1, precision, recall, accuracy, confusion matrix, threshold trade-offs, a calibration curve and Brier score. Scores are not calibrated probabilities.
- **Interpretation:** Random Forest and Gradient Boosting CV scores are close. K-Means clusters have different subscription rates but weak separation, so they are exploratory. GMM BIC was lowest at the largest tested component count.
- **Future work:** exact date-based evaluation, calibration, a cost-based threshold, a wider GMM search, deeper Gradient Boosting tuning, and SVC training on the full dataset.
