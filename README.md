# Classification & Regression Models
### End-to-End Supervised Machine Learning Projects

A collection of two end-to-end Supervised Machine Learning projects demonstrating how Classification and Regression problems are solved using Python, Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn.

The repository covers the complete machine learning workflow, starting from data auditing and exploratory data analysis (EDA) to preprocessing, model training, cross-validation, hyperparameter tuning, and final evaluation.

---

## 📌 Project Overview

This repository contains two independent machine learning projects.

| Project | Problem Type | Prediction Target |
|---|---|---|
| Student Success Analytics | Classification | `dropped_out` |
| Smart Manufacturing Quality | Regression | `production_cost` |

### 1. Student Success Analytics – Classification

**Business Problem**

An educational institution wants to identify students who may withdraw before completing their programme.

The objective is to build a classification model that identifies potential student dropouts so that the institution can plan mentoring, academic support, and student outreach.

**Target Variable:** `dropped_out`

- `0` – Student does not drop out.
- `1` – Student drops out.

**Dataset Overview**

- Initial records: 732
- Records after duplicate removal: 720
- Final records after missing-region removal: 699
- Features before target and exclusion columns: 15

**Data Preprocessing**

- Dataset inspection using Pandas.
- Missing-value identification.
- Duplicate removal using `record_id`.
- Standardization of categorical values.
- Numerical missing values handled using median imputation.
- Categorical missing values handled using `"not confirmed"`.
- Missing-region records removed.
- One-Hot Encoding for categorical features.
- StandardScaler for models that require numerical scaling.
- ColumnTransformer and Pipeline for preprocessing.

**Exploratory Data Analysis**

The project includes:

- Target class distribution.
- Numerical feature distributions.
- Outlier detection using boxplots.
- Numerical feature comparison by target class.
- Dropout rate by region.
- Numerical correlation heatmap.

**Target Distribution**

| Class | Distribution |
|---|---:|
| Class 0 | 63.66% |
| Class 1 | 36.34% |

The dataset has a moderately imbalanced target distribution.

**Machine Learning Algorithms**

Five classification algorithms were compared:

1. Logistic Regression
2. Gradient Boosting Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)

**Model Evaluation**

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

Stratified 5-Fold Cross-Validation was used to compare model performance.

**Cross-Validation Results**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.671 | 0.564 | 0.384 | 0.455 | 0.709 |
| Gradient Boosting | 0.655 | 0.535 | 0.380 | 0.443 | 0.646 |
| Random Forest | 0.671 | 0.565 | 0.389 | 0.459 | 0.679 |
| KNN | 0.649 | 0.526 | 0.310 | 0.386 | 0.629 |
| SVM | 0.682 | 0.633 | 0.296 | 0.400 | 0.666 |

**Hyperparameter Tuning**

Random Forest was optimized using GridSearchCV.

Parameters tested:

- `n_estimators`: [100, 200]
- `max_depth`: [None, 5, 10]
- `min_samples_leaf`: [1, 3]

Best parameters:

- `n_estimators = 100`
- `max_depth = 10`
- `min_samples_leaf = 3`

Best Cross-Validation F1-Score: **0.459**

**Final Classification Results**

| Metric | Test Result |
|---|---:|
| Accuracy | 65.0% |
| Precision | 0.529 |
| Recall | 0.353 |
| F1-Score | 0.424 |
| ROC-AUC | 0.658 |
| PR-AUC | 0.556 |

Additional analysis:

- Confusion Matrix
- Classification Report
- ROC Curve
- Precision-Recall analysis
- Probability prediction
- Classification threshold comparison
- Feature importance

**Classification Threshold Analysis**

Different probability thresholds were evaluated using out-of-fold predictions.

At a threshold of 0.30:

- Precision: 0.473
- Recall: 0.739
- F1-Score: 0.577

This demonstrates how changing the classification threshold can improve dropout detection at the cost of additional false positives.

---

### 2. Smart Manufacturing Quality – Regression

**Business Problem**

A manufacturing company wants to estimate the final production cost of a manufacturing batch.

The objective is to predict production expenses to support budgeting, production scheduling, and cost control.

**Target Variable:** `production_cost`

This is a continuous numerical prediction problem.

**Dataset Overview**

- Original dataset: 711 records (700 after removing 11 duplicate rows).
- Final dataset: 700 records.
- Prediction target: `production_cost`.
- Numerical and categorical predictors are included.

**Data Preprocessing**

- Dataset inspection and statistical summaries.
- Missing-value analysis.
- Duplicate detection and removal.
- Categorical value standardization.
- Numerical missing-value handling using median imputation.
- Categorical missing-value handling using mode imputation.
- Removal of `record_id` and `post_outcome_reg_3`.
- One-Hot Encoding.
- StandardScaler where appropriate.
- ColumnTransformer and Pipeline.

**Exploratory Data Analysis**

The regression project includes:

- Production cost distribution.
- Numerical feature distributions.
- Outlier detection using the IQR method.
- Scatter plots.
- Production cost comparison by region.
- Correlation heatmap.
- Region-wise production cost analysis.
- Segment-wise feature analysis.

**Key EDA Findings**

1. Average production cost: approximately ₹18,875.
2. Median production cost: approximately ₹18,533.
3. Most production costs fall between ₹16,000 and ₹21,000.
4. `numeric_3` has the strongest numerical correlation with production cost (approximately 0.629).
5. `numeric_4` has almost zero correlation with the target (approximately 0.001).

**Machine Learning Algorithms**

Five regression algorithms were compared:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Support Vector Regression (SVR)
5. K-Nearest Neighbors Regressor

**Model Evaluation Metrics**

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

**Test Set Model Comparison**

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1067.40 | 1350.26 | 0.716 |
| Random Forest | 1097.10 | 1354.04 | 0.715 |
| KNN | 1201.71 | 1565.14 | 0.619 |
| Decision Tree | 1335.04 | 1707.97 | 0.546 |
| SVR | 2017.46 | 2528.30 | 0.005 |

**Cross-Validation**

K-Fold Cross-Validation with 5 splits was used to evaluate model generalization.

| Model | CV MAE | CV RMSE | CV R² |
|---|---:|---:|---:|
| Linear Regression | 953.39 | 1223.48 | 0.800 |
| Random Forest | 1039.95 | 1390.48 | 0.738 |
| KNN | 1235.02 | 1570.53 | 0.668 |
| Decision Tree | 1433.84 | 1902.39 | 0.511 |
| SVR | 2108.63 | 2778.85 | -0.023 |

**Hyperparameter Tuning**

Random Forest Regressor was optimized using GridSearchCV.

Parameters tested:

- `n_estimators`: [100, 200]
- `max_depth`: [None, 8]
- `min_samples_leaf`: [1, 3]

Best parameters:

- `n_estimators = 200`
- `max_depth = None`
- `min_samples_leaf = 1`

**Tuning Comparison**

| Evaluation | CV RMSE |
|---|---:|
| Before Tuning | 1390.48 |
| After Tuning | 1388.11 |

The tuned model showed a small improvement in cross-validation RMSE.

**Final Tuned Random Forest Results**

| Metric | Result |
|---|---:|
| MAE | 1092.84 |
| RMSE | 1356.35 |
| R² | 0.714 |

**Model Diagnostics**

The project also includes:

- Actual vs Predicted Plot.
- Residual Distribution.
- Residuals vs Predictions.
- Permutation Feature Importance.

**Feature Importance Findings**

The most influential features according to permutation importance were:

1. `numeric_3`
2. `numeric_2`
3. `numeric_1`
4. `binary_flag`

---

## 🛠️ Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Jupyter Notebook | Model development |

### Scikit-learn Components

- Pipeline
- ColumnTransformer
- SimpleImputer
- OneHotEncoder
- StandardScaler
- train_test_split
- StratifiedKFold
- KFold
- cross_validate
- GridSearchCV
- Classification Metrics
- Regression Metrics
- Permutation Importance

---

## 📂 Repository Structure

```text
classification-regression-models/
│
├── classification_model.ipynb
│
├── regrssion_model.ipynb
│
├── README.md
│
└── requirements.txt
```

---

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/classification-regression-models.git
```

**2. Navigate to the project directory**

```bash
cd classification-regression-models
```

**3. Install dependencies**

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

**4. Launch Jupyter Notebook**

```bash
jupyter notebook
```

**5. Open either notebook**

- `classification_model.ipynb`
- `regrssion_model.ipynb`

Note: The original assessment datasets are referenced as `DATASET.csv` and `DATASET.CSV` in the notebooks. Place the corresponding dataset files in the appropriate working directory before execution. They are not included in this repository structure.

---

## 📊 Key Machine Learning Concepts Demonstrated

- Supervised Learning
- Classification vs Regression
- Exploratory Data Analysis
- Data Cleaning
- Missing Value Imputation
- Outlier Detection
- Feature Engineering and Encoding
- Data Leakage Awareness
- Model Pipelines
- Feature Scaling
- Train-Test Split
- Cross-Validation
- Overfitting and Generalization
- Hyperparameter Optimization
- GridSearchCV
- Classification Threshold Optimization
- Confusion Matrix
- Residual Analysis
- Feature Importance

---

## 🔍 Important Observations & Limitations

- In classification, Random Forest achieved a training F1-score of 1.00 but a CV F1-score of approximately 0.459, indicating a substantial overfitting gap.
- Logistic Regression achieved the highest CV ROC-AUC (0.709), while Random Forest achieved the highest CV F1 (0.459).
- In regression, Linear Regression slightly outperformed Random Forest on the initial held-out test comparison.
- Random Forest tuning produced only a small improvement in CV RMSE.
- The classification dataset contains `random_noise_feature`, which should be investigated before interpreting its feature importance.
- The regression notebook retains `event_date` and `post_outcome_cls_3` as predictors. Their availability at the intended prediction time should be verified to avoid data leakage.
- Model selection should consider generalization, business requirements, and the actual cost of prediction errors.

The reported results are specific to the supplied datasets and train/test splits. They should not be interpreted as guaranteed performance on new datasets.

---

## 🎯 Project Objective

The main objective of this repository is to demonstrate practical understanding of two major branches of Supervised Machine Learning:

**Classification:** Predicting categorical outcomes using multiple classification algorithms.

**Regression:** Predicting continuous numerical values using multiple regression algorithms.

Both projects demonstrate an end-to-end approach to building, comparing, tuning, and evaluating machine learning models.

---

**Author:** Mohit Boura

**Domain:** Data Science | Machine Learning | Data Analytics

**GitHub:** https://github.com/mohitboura342-ui

