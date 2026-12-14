import pypandoc

readme = r"""# Laptop Price Prediction Using Machine Learning

A student-friendly regression project that uses laptop specifications to predict laptop prices. The project explores the dataset, cleans and prepares the data, compares three regression algorithms, tunes a Random Forest model, evaluates predictions, and identifies influential features.

---

## 1. Project Overview

Laptop prices can vary depending on specifications such as brand, processor, graphics card, RAM, storage, operating system, and intended usage. This project uses these details to build machine learning models that estimate laptop prices.

The main objective is to:

- Explore and understand the laptop dataset.
- Clean missing and duplicate data.
- Create useful numerical features from RAM and storage.
- Train and compare multiple regression algorithms.
- Evaluate models using MAE, RMSE, and R-squared.
- Tune model settings using GridSearchCV.
- Identify important input features.
- Discuss practical uses and ethical considerations.

**Problem type:** Supervised machine learning – regression  
**Target variable:** `price`  
**Train-test split:** 90% training and 10% testing  
**Cross-validation:** 5-fold cross-validation

> The target price is kept in the units provided by the dataset. Confirm the dataset's original currency and source before describing the prices as a particular currency.

---

## 2. Dataset Information

The project uses:

`05_extract_usage_purpose_features.csv`

The uploaded dataset contains **27,456 rows and 18 columns** before cleaning.

| Column | Description |
|---|---|
| `brand` | Laptop manufacturer or brand |
| `name` | Laptop model name |
| `price` | Laptop price; this is the prediction target |
| `cpu` | Processor description |
| `gpu` | Graphics processor description |
| `storage` | Storage capacity as recorded in the dataset |
| `ram` | RAM capacity as recorded in the dataset |
| `os` | Operating system |
| `extract_cpu_brand` | Extracted CPU manufacturer |
| `cpu_ryzen_series` | Extracted AMD Ryzen series information |
| `intel_core_series` | Extracted Intel Core series information |
| `cpu_gen` | Extracted CPU generation information |
| `cpu_priority` | CPU-related priority feature |
| `os_priority` | Operating-system priority feature |
| `gpu_priority` | GPU-related priority feature |
| `ram_priority` | RAM-related priority feature |
| `storage_priority` | Storage-related priority feature |
| `usage_purpose` | Intended laptop usage category |

### Initial dataset observations

- Total records: **27,456**
- Total columns: **18**
- Exact duplicate rows: **2,846**
- Missing values are present in several hardware and extracted specification columns.
- The `price` target has no missing values in the supplied CSV.

The notebook prints the current dataset statistics and missing-value counts when it runs. The number of rows after cleaning may change if the source CSV is updated.

---

## 3. Project Workflow

The notebook follows these steps.

### Step 1 – Import Libraries

The project uses Python libraries for data handling, visualisation, preprocessing, model training, evaluation, and saving the trained model.

Main libraries:

- `pandas` and `numpy` – data handling and numerical operations
- `matplotlib` and `seaborn` – charts and exploratory analysis
- `scikit-learn` – preprocessing, regression, cross-validation, tuning, and evaluation
- `joblib` – saving the trained model

### Step 2 – Load the Dataset

The CSV file is read into a pandas DataFrame. The notebook checks:

- Dataset dimensions
- Column names and data types
- Summary statistics
- Missing values
- Duplicate records

### Step 3 – Exploratory Data Analysis (EDA)

EDA is used to understand patterns and possible data-quality issues before model training.

The notebook includes:

- Price distribution histogram
- Log-transformed price distribution
- Laptop brand counts
- Price comparison by brand
- Price comparison by usage purpose
- Correlation heatmap for suitable numerical columns
- IQR-based check for possible price outliers

Possible outliers are identified but are **not automatically removed**, because unusually expensive laptops may be genuine products.

### Step 4 – Data Cleaning and Feature Engineering

The cleaning process:

1. Removes exact duplicate rows.
2. Converts `price` to a numeric value.
3. Removes rows where the target price is missing or not positive.
4. Converts RAM values into a numerical `ram_gb` feature.
5. Converts storage values into a numerical `storage_gb` feature.
6. Removes the original `ram` and `storage` text columns after conversion.
7. Removes `name`, `cpu_ryzen_series`, and `intel_core_series` from the model inputs.

The two CPU-series columns are removed because they have many missing values and are not consistently populated across different processor families. The original `cpu` description and other CPU-related fields remain available as model inputs.

**Note:** The RAM and storage conversion function recognises TB, GB, and MB units. Check unusual or combined storage descriptions manually to ensure they are interpreted correctly.

### Step 5 – Select Input Features and Target

The target variable is:

`price`

All remaining columns are used as input features (`X`). The target is stored separately as (`y`).

The dataset is split into:

- **90% training data** – used to train and tune the models.
- **10% testing data** – held aside for final evaluation.

The split uses `random_state=42` so that the same split can be reproduced.

### Step 6 – Preprocess the Data

Numerical and categorical features need different preprocessing.

**Numerical features:**

- Missing values are filled using the median.
- A missing-value indicator is added where applicable.
- Features are standardised using `StandardScaler`.

**Categorical features:**

- Missing values are replaced with `Not specified`.
- `OneHotEncoder` converts categories into numerical columns.
- `handle_unknown='ignore'` allows the model to handle categories not seen during training.

Preprocessing is included inside the model pipeline. This is important because, during cross-validation, the imputer, scaler, and encoder are fitted using each training fold rather than the validation fold. This helps reduce data leakage.

### Step 7 – Train Regression Models

The project compares three algorithms:

| Algorithm | Purpose |
|---|---|
| Ridge Regression | A linear regression model with regularisation |
| Decision Tree Regressor | Learns decision rules and non-linear relationships |
| Random Forest Regressor | Combines multiple decision trees to improve predictive performance |

The target price is log-transformed during model fitting using `log1p` and converted back to the original scale for predictions using `expm1`. This can help when prices are strongly right-skewed.

### Step 8 – 5-Fold Cross-Validation

The training data is assessed using 5-fold cross-validation.

The training data is divided into five parts. Each part is used once for validation while the other four parts are used for training.

The notebook compares the average:

- MAE
- RMSE
- R-squared

This gives a more reliable comparison than relying on a single training/validation split.

### Step 9 – Hyperparameter Tuning

`GridSearchCV` is used to tune the Random Forest model.

The search tests combinations of:

- Number of trees (`n_estimators`)
- Maximum tree depth (`max_depth`)
- Minimum samples per leaf (`min_samples_leaf`)
- Number or proportion of features considered (`max_features`)

The best combination is selected using cross-validation RMSE. The held-out 10% test set is not used to select the parameters.

### Step 10 – Final Model Evaluation

The tuned Random Forest model is evaluated on the unseen test set using:

| Metric | Meaning | Preferred result |
|---|---|---|
| MAE | Average absolute difference between actual and predicted prices | Lower |
| RMSE | Error measure that penalises larger errors more strongly | Lower |
| R-squared | Proportion of target variation explained by the model | Closer to 1 |

The notebook also creates:

- Actual versus predicted price scatter plot
- Prediction residual distribution
- A table comparing actual and predicted prices

The actual metric values are generated when the notebook is executed; they are not pre-filled in this README.

### Step 11 – Feature Importance

Permutation importance is calculated using a sample of the test data.

The method shuffles one input feature at a time and measures how much the model's RMSE worsens. A larger positive increase suggests that the feature is more useful to the fitted model.

Feature importance indicates model reliance, not proof that a feature causes a laptop's price to change.

### Step 12 – Save the Model and Predictions

The final fitted pipeline is saved as:

`laptop_price_prediction_model.joblib`

The test-set prediction comparison is saved as:

`laptop_price_test_predictions.csv`

The saved pipeline includes preprocessing and the trained estimator, so new data can be passed through the same transformations.

---

## 4. Installation and Requirements

Use Python 3.9 or newer where possible.

Install the required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

Alternatively, in a Jupyter Notebook cell:

```python
%pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

---

## 5. How to Run the Project

### Option A – Jupyter Notebook

1. Download or clone this project.
2. Put the CSV file and notebook in the same folder.
3. Open a terminal in that folder.
4. Start Jupyter:

```bash
jupyter notebook
```

5. Open `Laptop_Price_Prediction_Full_Student_Notebook.ipynb`.
6. Run the notebook cells from top to bottom.
7. Review the charts, cross-validation results, tuned parameters, and final test metrics.

### Option B – Python Script

Make sure the CSV file is in the same folder as the script. Then run:

```bash
python Laptop_Price_Prediction_Full_Student_Code.py
```

The script prints the model results and saves the model and prediction CSV when execution completes.

### Recommended folder structure

```text
Laptop-Price-Prediction/
│
├── 05_extract_usage_purpose_features.csv
├── Laptop_Price_Prediction_Full_Student_Notebook.ipynb
├── Laptop_Price_Prediction_Full_Student_Code.py
├── README.md
│
├── laptop_price_prediction_model.joblib
└── laptop_price_test_predictions.csv
```

The last two files are generated after a successful run.

---

## 6. Expected Outputs

After running the project successfully, you should see:

- Dataset information and missing-value summary
- EDA charts
- Cleaned dataset information
- Training and testing record counts
- 5-fold cross-validation comparison
- Best Random Forest hyperparameters
- Final test MAE, RMSE, and R-squared
- Actual versus predicted price plot
- Residual plot
- Permutation feature-importance table and chart

Generated files:

| File | Purpose |
|---|---|
| `laptop_price_prediction_model.joblib` | Saved preprocessing and prediction pipeline |
| `laptop_price_test_predictions.csv` | Actual prices, predicted prices, and absolute errors |

---

## 7. Domain Applications

A laptop price prediction model may support:

- **Retailers:** estimating a reasonable listing price for a laptop.
- **Online marketplaces:** providing an estimated price range to sellers and buyers.
- **Customers:** comparing prices of laptops with similar specifications.
- **Inventory teams:** supporting price planning and product comparisons.
- **Researchers and students:** studying how hardware specifications relate to laptop prices.

The model should be treated as a decision-support tool, not as a source of guaranteed market prices. Actual prices can change with discounts, stock availability, location, product condition, and market demand.

---

## 8. Ethical Considerations and Limitations

### Data privacy and consent

The supplied dataset appears to describe laptop products rather than individual people. However, the dataset's original source and collection process should be checked. If any personal or seller information is present in future versions, it should be handled lawfully and removed or protected where appropriate. Data should be collected and used with suitable permission.

### Fairness and representation

Some laptop brands or specification combinations may appear much more frequently than others. The model may therefore perform less accurately for less common brands or unusual configurations. Performance should be checked across relevant groups where the dataset has enough examples.

### Price accuracy and consequences

An inaccurate prediction could lead a seller to underprice or overprice a laptop, or could mislead a buyer comparing products. Predictions should be reviewed alongside current market prices and product condition.

### Data quality and changing markets

The dataset may contain outdated prices, inconsistent specifications, or missing hardware information. Laptop prices also change over time. A model trained on historical data may become less accurate as new processors, GPUs, and products enter the market.

### Model limitations

- The model learns patterns from the supplied dataset; it does not know the live market price.
- Missing specifications can reduce prediction quality.
- Removing exact duplicate rows assumes repeated identical records are accidental duplicates. If repeated rows represent separate valid listings, this decision should be reviewed.
- Permutation importance describes predictive usefulness, not causation.
- The model's results depend on the quality and representativeness of the dataset.

---

## 9. Reproducibility

The project uses `random_state=42` for the train-test split, cross-validation shuffling, and model components where applicable. This supports repeatable results when the same data and software environment are used.

Small differences may still occur with different library versions or hardware configurations.

---

## 10. Project Summary

This project demonstrates a complete regression workflow, starting from raw laptop data and ending with a tuned model and test predictions. It applies exploratory data analysis, data cleaning, feature engineering, preprocessing pipelines, three regression algorithms, cross-validation, hyperparameter tuning, model evaluation, and permutation feature importance.

The main learning outcome is understanding how laptop specifications can be used to estimate price and how to evaluate the reliability and limitations of a machine learning regression model.

---

## 11. Author

**Project:** Laptop Price Prediction Using Machine Learning  
**Type:** Academic / Student Machine Learning Project  
**Language:** Python  
**Main Framework:** Scikit-learn
"""

output_path = "/mnt/data/README_Laptop_Price_Prediction.md"
pypandoc.convert_text(readme, "md", format="md", outputfile=output_path, extra_args=["--standalone"])
print(f"Created: {output_path}")
