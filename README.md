from pypandoc import convert_text

readme = """# Laptop Price Prediction | Machine Learning Project

A complete Python regression project to analyse laptop specifications, compare machine-learning models, and predict laptop prices.

---

## Project Files

Keep these files in the **same folder**:

```text
Laptop-Price-Prediction/
├── 05_extract_usage_purpose_features.csv
├── Laptop_Price_Prediction_Full_Student_Notebook.ipynb
├── Laptop_Price_Prediction_Full_Student_Code.py
└── README.md
```

## 1. Setup

Install Python 3.9+ and open a terminal in the project folder.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

## 2. Run the Analysis

### Option A — Jupyter Notebook

```bash
jupyter notebook
```

1. Open `Laptop_Price_Prediction_Full_Student_Notebook.ipynb`.
2. Select **Kernel → Restart & Run All** (or run each cell from top to bottom).
3. Wait for all cells to finish.
4. Review the outputs and charts.

### Option B — Python Script

```bash
python Laptop_Price_Prediction_Full_Student_Code.py
```

Wait until the script completes to see the results and generated files.

## 3. Analysis Workflow

The notebook and script perform the following steps in order:

1. **Import libraries** — load the required Python packages.
2. **Load dataset** — read the CSV file and inspect its structure.
3. **Initial analysis** — check shape, columns, data types, missing values, duplicates, and statistics.
4. **Exploratory Data Analysis** — generate price distributions, brand comparisons, usage-purpose comparisons, a correlation heatmap, and an outlier check.
5. **Clean data** — remove exact duplicates and invalid target-price rows.
6. **Feature engineering** — convert RAM and storage values into GB; remove selected columns.
7. **Prepare features** — separate input variables (`X`) and target (`price`).
8. **Split data** — create 90% training and 10% testing sets.
9. **Preprocess data** — impute missing values, scale numerical features, and encode categorical features.
10. **Train models** — fit Ridge Regression, Decision Tree, and Random Forest.
11. **Cross-validation** — compare models using 5-fold CV.
12. **Tune model** — use GridSearchCV to find better Random Forest settings.
13. **Evaluate model** — calculate MAE, RMSE, and R² on the test set.
14. **Visualise predictions** — plot actual versus predicted prices and residuals.
15. **Feature importance** — estimate which input features the model relies on.
16. **Save results** — export the trained model and test predictions.

## 4. Evaluation Metrics

| Metric | What to look for |
|---|---|
| MAE | Lower is better |
| RMSE | Lower is better |
| R² | Closer to 1 is better |

The actual scores are produced when you run the notebook or script.

## 5. Generated Files

After a successful run, the project creates:

```text
laptop_price_prediction_model.joblib
laptop_price_test_predictions.csv
```

- `laptop_price_prediction_model.joblib` — trained preprocessing and prediction pipeline.
- `laptop_price_test_predictions.csv` — actual prices, predicted prices, and prediction errors.

## 6. Important Notes

- Keep the CSV file in the same folder as the notebook or Python script.
- Run the analysis from the first step to the last step.
- The model predicts prices in the original units used by the dataset. Confirm the source currency before reporting it.
- Results depend on the dataset and installed library versions.
"""

output_path = "/mnt/data/README_Laptop_Price_Prediction_Quick_Start.md"
convert_text(readme, "md", format="md", outputfile=output_path, extra_args=["--standalone"])
print(output_path)
