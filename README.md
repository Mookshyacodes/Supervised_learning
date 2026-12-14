from pypandoc import convert_text

readme = """# Laptop Price Prediction | Machine Learning Project

A complete Python regression project to analyse laptop specifications, compare machine-learning models.
Source of data: Kaggle
https://www.kaggle.com/datasets/yaesnurma/laptop-dataset-in-e-commerce-labeled?select=05_extract_usage_purpose_features.csv
---

## Project Files

Keep these files in the **same folder**:

```text
Supervised_learning/
├── 05_extract_usage_purpose_features.csv
├── supervised_learning.ipynb
└── README.md
```

## 1. Setup

Install Python 3.9+ and open a terminal in the project folder.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn 
```

## 2. Run the Analysis

```bash
jupyter notebook
```

1. Open `supervised_learning.ipynb`.
2. Select **Kernel → Restart & Run All** (or run each cell from top to bottom).
3. Wait for all cells to finish.
4. Review the outputs and charts.

## 3. Analysis Workflow

The notebook and script perform the following steps in order:

1. **Import libraries** — load the required Python packages.
2. **Load dataset** — read the CSV file and inspect its structure.
3. **Initial analysis** — check shape, columns, data types, missing values, duplicates, and statistics.
4. **Exploratory Data Analysis** — generate price distributions, brand comparisons, usage-purpose comparisons, a correlation heatmap.
5. **Clean data** — remove exact duplicates and invalid target-price rows.
6. **Feature engineering** — convert RAM and storage values into GB; remove selected columns.
7. **Prepare features** — separate input variables (`X`) and target (`price`).
8. **Split data** — create 80% training and 20% testing sets.
9. **Preprocess data** — impute missing values, scale numerical features, and encode categorical features.
10. **Train models** — fit Linear Regression, Support Vector Machine, and Random Forest.
11. **Cross-validation** — compare models using 5-fold CV.
12. **Tune model** — use GridSearchCV to find better Random Forest settings.
13. **Evaluate model** — calculate MAE, RMSE, and R² on the test set.
15. **Feature importance** — estimate which input features the model relies on.

## 4. Evaluation Metrics

| Metric | What to look for |
|---|---|
| MAE | Lower is better |
| RMSE | Lower is better |
| R² | Closer to 1 is better |

The actual scores are produced when you run the notebook or script.

## 6. Important Notes

- Keep the CSV file in the same folder as the notebook or Python script.
- Run the analysis from the first step to the last step.
- Results depend on the dataset and installed library versions.
"""
