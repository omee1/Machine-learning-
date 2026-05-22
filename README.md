# Algerian Forest Fires — FWI Prediction using Regression Models

A machine learning project that predicts the **Fire Weather Index (FWI)** from meteorological and FWI system component data collected across two regions of Algeria. The project covers end-to-end data preprocessing, exploratory analysis, feature selection, and a full comparison of four regression models with cross-validation.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Workflow](#workflow)
  - [1. Data Loading](#1-data-loading)
  - [2. Data Cleaning](#2-data-cleaning)
  - [3. Exploratory Data Analysis](#3-exploratory-data-analysis)
  - [4. Feature Engineering & Selection](#4-feature-engineering--selection)
  - [5. Standardization](#5-standardization)
  - [6. Model Training](#6-model-training)
  - [7. Cross-Validation](#7-cross-validation)
- [Models](#models)
- [Results](#results)
- [Cross-Validation Results](#cross-validation-results)
- [Key Findings](#key-findings)
- [Technologies Used](#technologies-used)

---

## Overview

The Fire Weather Index (FWI) is a numeric rating of fire intensity — a key output of the Canadian Forest Fire Weather Index System. This project predicts FWI from weather observations (temperature, humidity, wind, rain) and intermediate FWI components (FFMC, DMC, DC, ISI, BUI) collected across the **Bejaia** and **Sidi Bel-abbes** regions of Algeria from June to September 2012.

---

## Dataset

**File:** `Algerian_forest_fires_dataset_UPDATE.csv`  
**Cleaned output:** `cleaned_data.csv`  
**Records:** 243 (after cleaning)  
**Coverage:** June–September 2012, two Algerian regions

| # | Feature | Description | Range |
|---|---|---|---|
| 1 | Date | Day/Month/Year | Jun–Sep 2012 |
| 2 | Temperature | Max noon temperature (°C) | 22–42 |
| 3 | RH | Relative Humidity (%) | 21–90 |
| 4 | Ws | Wind speed (km/h) | 6–29 |
| 5 | Rain | Total daily rainfall (mm) | 0–16.8 |
| 6 | FFMC | Fine Fuel Moisture Code | 28.6–92.5 |
| 7 | DMC | Duff Moisture Code | 1.1–65.9 |
| 8 | DC | Drought Code | 7–220.4 |
| 9 | ISI | Initial Spread Index | 0–18.5 |
| 10 | BUI | Buildup Index | 1.1–68 |
| 11 | **FWI** | **Fire Weather Index (Target)** | 0–31.1 |
| 12 | Classes | Fire / Not Fire | Binary |
| 13 | Region | Bejaia (0) / Sidi Bel-abbes (1) | Binary |

**Train/Test Split:** 75% / 25%, `random_state=42`

---

## Project Structure

```
algerian-forest-fires-regression/
│
├── Algerian_forest_fires_dataset_UPDATE.csv   # Raw dataset
├── cleaned_data.csv                           # Cleaned & processed dataset
├── regression.ipynb                           # Main Jupyter notebook
└── README.md                                  # Project documentation
```

---

## Installation

**Prerequisites:** Python 3.8+

Install required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

Then launch the notebook:

```bash
jupyter notebook regression.ipynb
```

---

## Workflow

### 1. Data Loading

```python
df = pd.read_csv('Algerian_forest_fires_dataset_UPDATE.csv')
```

Region labels are assigned based on row position in the raw file:

```python
df.loc[:122, 'Region'] = 0   # Bejaia region
df.loc[122:, 'Region'] = 1   # Sidi Bel-abbes region
```

### 2. Data Cleaning

The raw dataset required several cleaning steps before it was model-ready:

```python
# Drop null rows
df = df.dropna().reset_index(drop=True)

# Remove the separator row between regions (row 122)
df = df.drop(122).reset_index(drop=True)

# Strip whitespace from column names
df.columns = df.columns.str.strip()

# Cast numeric columns from object to correct dtypes
df[['day', 'month', 'year', 'Temperature', 'RH', 'Ws']] = \
    df[['day', 'month', 'year', 'Temperature', 'RH', 'Ws']].astype(int)

obj_cols = [c for c in df.columns if df[c].dtype == 'object' and c != 'Classes']
df[obj_cols] = df[obj_cols].astype(float)

# Save cleaned data
df.to_csv('cleaned_data.csv', index=False)
```

Key issues addressed: mixed dtypes across columns (all imported as `object`), a stray separator row in the middle of the CSV, and whitespace in column names causing silent lookup failures.

### 3. Exploratory Data Analysis

Several visualizations are generated to understand the data before modeling:

**Class distribution (Pie chart)**
```python
percentage = df_copy['Classes'].value_counts(normalize=True)
plt.pie(percentage, labels=['not fire', 'fire'], autopct='%1.1f%%')
```

**Correlation heatmap**
```python
sns.heatmap(df_copy.corr(), annot=True, cmap='coolwarm')
```
Used to identify highly correlated features before feature selection.

**Fire distribution by month (Count plot)**
```python
sns.countplot(x='month', hue='Classes', data=df)
```
Shows which months have the highest fire frequency across the dataset.

**FWI distribution (Boxplot)**
```python
sns.boxplot(df_copy['FWI'])
```

### 4. Feature Engineering & Selection

Date columns (`day`, `month`, `year`) are dropped as they are not informative features for the regression task. The `Classes` column is encoded to numeric:

```python
df['Classes'] = df['Classes'].map({'not fire': 1, 'fire': 0})
```

A custom correlation-based feature selection function removes highly correlated features (threshold: 0.85) to reduce multicollinearity:

```python
def correlation(dataset, threshold):
    col_corr = set()
    corr_matrix = dataset.corr()
    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                col_corr.add(corr_matrix.columns[i])
    return col_corr

cor = correlation(x_train, 0.85)
x_train.drop(labels=cor, axis=1, inplace=True)
x_test.drop(labels=cor, axis=1, inplace=True)
```

This step is applied to the training set only, and the same columns are dropped from the test set — preventing data leakage.

### 5. Standardization

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train1 = scaler.fit_transform(x_train)
x_test1 = scaler.transform(x_test)
```

Boxplots are generated before and after scaling to confirm that all features are brought to a comparable scale. The scaler is fit **only on training data**.

### 6. Model Training

Each model is trained on the scaled training set and evaluated on the test set:

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

model.fit(x_train1, y_train)
y_pred = model.predict(x_test1)

print('MAE:', mean_absolute_error(y_test, y_pred))
print('R² Score:', r2_score(y_test, y_pred))
print('MSE:', mean_squared_error(y_test, y_pred))
```

A scatter plot of actual vs. predicted FWI values is generated after each model.

### 7. Cross-Validation

Cross-validated variants (`LassoCV`, `RidgeCV`, `ElasticNetCV`) are used to automatically find optimal regularization hyperparameters:

```python
from sklearn.linear_model import LassoCV, RidgeCV, ElasticNetCV

regressor = LassoCV()
regressor.fit(x_train1, y_train)
y_pred = regressor.predict(x_test1)
```

---

## Models

### Linear Regression
No regularization. Minimizes the sum of squared residuals. Serves as the performance baseline for all other models.

### Lasso Regression (L1)
Adds an L1 penalty — the sum of the absolute values of coefficients — to the loss function. This can shrink some coefficients to exactly zero, acting as automatic feature selection. Sensitive to the `alpha` hyperparameter.

### Ridge Regression (L2)
Adds an L2 penalty — the sum of squared coefficients. Shrinks all coefficients toward zero but never to exactly zero. Especially effective when features are correlated. Less sensitive to hyperparameter choice than Lasso.

### ElasticNet (L1 + L2)
Combines both Lasso and Ridge penalties, controlled by `alpha` and `l1_ratio`. Flexible but requires tuning two hyperparameters. Most beneficial in datasets with many correlated features.

---

## Results

### Before Cross-Validation

| Model | MAE | MSE | R² Score | Verdict |
|---|---|---|---|---|
| Linear | 0.5468 | 0.6743 | 0.9848 | 🏆 Best |
| Ridge | 0.5642 | 0.6949 | 0.9843 | Strong — close to Linear |
| Lasso | 1.1332 | 2.2483 | 0.9492 | Over-penalized |
| ElasticNet | 1.8822 | 5.5173 | 0.8753 | Poor — needs tuning |

Linear Regression is the clear winner at default settings. Lasso and ElasticNet suffer from excessive regularization at their default `alpha` values.

---

## Cross-Validation Results

| Model | MAE | MSE | R² Score | Change |
|---|---|---|---|---|
| Ridge | 0.5642 | 0.6949 | 0.9843 | Unchanged — already optimal |
| Lasso | 0.6200 | 0.7925 | 0.9821 | ✅ MSE: 2.248 → 0.792 |
| ElasticNet | 0.6576 | 0.8223 | 0.9814 | ✅ MSE: 5.517 → 0.822 |

Cross-validation had no effect on Ridge (its default alpha was already well-suited), but dramatically recovered both Lasso and ElasticNet. After tuning, all three regularized models cluster tightly between R² 0.981–0.984.

---

## Key Findings

**Ridge is the most robust model.** Its performance was identical before and after cross-validation, indicating it is naturally well-calibrated for this dataset's feature structure. In production, it is the safest choice.

**Lasso and ElasticNet are highly alpha-sensitive.** With default settings, both models over-regularized and performed poorly. Cross-validation recovered them significantly — Lasso's MSE fell by 65% and ElasticNet's by 85%.

**After CV, all models are competitive.** The narrow R² range (0.981–0.984) suggests that FWI is genuinely well-predicted by linear combinations of the selected features, and regularization provides only marginal improvement over plain Linear Regression.

**ElasticNet adds complexity without meaningful gain.** It requires tuning two hyperparameters (`alpha` and `l1_ratio`) and still scores slightly below Ridge after CV. Not justified for this dataset.

**Correlation-based feature selection was important.** Several FWI component features (FFMC, DMC, DC, ISI, BUI) are highly correlated by design (they are sequentially computed indices). Dropping features above the 0.85 correlation threshold reduced multicollinearity before training.

### Recommended Model

> **Ridge Regression (RidgeCV)** — best balance of performance, stability, and simplicity. Use Linear Regression if full interpretability is required and overfitting is not a concern.

---

## Technologies Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading, cleaning, type conversion |
| `numpy` | Numerical operations |
| `matplotlib` | Scatter plots, pie charts, boxplots |
| `seaborn` | Heatmaps, countplots, styled boxplots |
| `scikit-learn` | Preprocessing, model training, CV, evaluation metrics |

---

## License

This project is for educational and research purposes. Dataset sourced from the UCI Machine Learning Repository.
