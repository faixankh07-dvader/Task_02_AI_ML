# Task 02 – Build and Compare Machine Learning Models: Retail Demand Forecasting

Devixo Solutions AI/ML Internship Program – Task 02.

Builds and compares several machine learning models on the Kaggle **Retail Store Inventory Forecasting** dataset (73,100 daily store-product records), covering preprocessing, model development, evaluation, comparison, hyperparameter tuning and a conclusion.

## Problem framing

- **Classification:** predict whether daily demand is High or Low (High = `Units Sold` above the training median of 108). Models: Logistic Regression, Decision Tree, Random Forest, XGBoost.
- **Regression:** predict `Units Sold`. Models: Linear Regression, Decision Tree, Random Forest, XGBoost.

## Method highlights

- **Chronological split:** training on dates before 2023-08-08 (58,400 rows), testing on the rest (14,700 rows), so models never train on the future.
- **Leakage control:** `Demand Forecast` and `Units Ordered` are dropped; `Year` and `Day` are dropped because the test period contains an unseen year.
- **Scaling fitted on the training set only;** scaled data for Logistic and Linear Regression, unscaled for tree-based models.
- **Tuning:** `GridSearchCV` and `RandomizedSearchCV` with a 3-fold `TimeSeriesSplit`, scored by ROC-AUC. The test set is not used during tuning.

## Results (test set)

**Classification (tuned)**

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.7063 | 0.7004 | 0.7852 |
| Decision Tree | 0.7245 | 0.7509 | 0.7829 |
| Random Forest | 0.7233 | 0.7511 | 0.7849 |
| XGBoost | 0.7242 | 0.7499 | 0.7849 |
| Baseline (majority class) | 0.5075 | 0.0000 | – |

**Regression**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 68.59 | 87.60 | 0.3449 |
| Decision Tree | 68.80 | 87.95 | 0.3396 |
| Random Forest | 68.77 | 87.88 | 0.3406 |
| XGBoost | 68.77 | 87.95 | 0.3395 |
| Baseline (train mean) | 88.79 | 108.22 | 0.0000 |

## Key findings

- Only `Inventory Level` carries a meaningful signal (correlation about 0.59 with `Units Sold`); every other feature is within ±0.003.
- All models beat the baseline clearly but perform almost identically, so model choice rests on simplicity and speed.
- **Recommended:** Linear Regression for forecasting `Units Sold`; the tuned Decision Tree (max_depth=4, min_samples_leaf=50) for the High/Low label.

## Limitations

- The dataset appears synthetic; results do not describe real retail demand.
- Forecast error is large (MAE about 69 units against an average demand of about 136).
- The tree-based classifiers over-predict High (about 61% of rows against 49% actual).

## Project structure

```
Task_02_AI_ML/
├── dataset/                 # place retail_store_inventory.csv here (not committed)
├── notebook/
│   └── Task_02_Retail_Demand_Forecasting.ipynb
├── images/                  # saved charts
├── outputs/
│   ├── model_comparison.csv
│   ├── tuning_results.csv
│   ├── regression_results.csv
│   ├── best_model.joblib             # tuned Decision Tree classifier
│   └── best_regression_model.joblib  # Linear Regression + scaler
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
jupyter notebook
```

1. Download the **Retail Store Inventory Forecasting Dataset** from Kaggle and save the CSV as `dataset/retail_store_inventory.csv`.
2. Open `notebook/Task_02_Retail_Demand_Forecasting.ipynb` and choose **Kernel → Restart & Run All**. The tuning step takes a few minutes.

## Author

M Faizan Khan – github.com/faixankh07-dvader
