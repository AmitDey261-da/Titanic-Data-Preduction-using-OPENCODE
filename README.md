# 🚢 Titanic Survival Prediction using OPENCODE

> **A complete end-to-end Machine Learning project: From Exploratory Data Analysis to Model Deployment**
> Built entirely using [OPENCODE](https://opencode.ai) - an AI-powered CLI tool for software engineering.

---

## 📋 Project Overview

This project uses the **Titanic dataset** (Kaggle competition) to predict passenger survival based on features like age, gender, ticket class, fare, and family size.

**What we built:**
| Notebook | Description |
|----------|-------------|
| `Data_Study.ipynb` | Complete Exploratory Data Analysis with 13+ visualizations |
| `Titanic_ML.ipynb` | 10 ML models with hyperparameter tuning & comparison |

---

## 📁 Files in this Repository

| File | Size | Purpose |
|------|------|---------|
| `train.csv` | 61 KB | Training data (891 passengers, 12 features) |
| `test.csv` | 29 KB | Test data (418 passengers) |
| `Data_Study.ipynb` | 1.7 MB | EDA notebook with all visualizations |
| `Titanic_ML.ipynb` | 775 KB | ML notebook with model training & evaluation |
| `best_titanic_model.pkl` | 1.4 KB | Serialized best model for deployment |
| `images/` | - | Chart images used in this README |

---

## 🔬 Data Study (`Data_Study.ipynb`)

### Libraries Used

```python
import numpy as np        # Numerical operations
import pandas as pd       # Data manipulation & analysis
import matplotlib.pyplot as plt  # Plotting library
import seaborn as sns     # Statistical visualizations
```

### 1. Data Loading

```python
# Load dataset into a DataFrame
df = pd.read_csv("train.csv")
```

**`pd.read_csv()`** - Reads CSV files into a pandas DataFrame (table with rows & columns).

### 2. Initial Inspection Functions

```python
df.shape        # Returns (rows, columns) - e.g., (891, 12)
df.head(10)     # Shows first 10 rows
df.tail(5)      # Shows last 5 rows
df.info()       # Data types & non-null counts
df.describe()   # Statistical summary (mean, std, min, max, quartiles)
df.isnull().sum()  # Count missing values per column
```

**What each function does:**
- **`df.shape`** - Tells us the dataset dimensions. Our data: 891 passengers × 12 columns.
- **`df.head()` / `tail()`** - Preview data to understand format. Head shows start, tail shows end.
- **`df.describe()`** - Generates statistics like mean (average), std (spread), min/max (range), and percentiles (25%, 50%, 75%).
- **`df.isnull().sum()`** - Counts missing (NaN) values. Critical for data quality assessment.

### 3. Missing Value Analysis

```python
# Visualize missing data
missing_counts = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100)
```

**Findings:**
- **Cabin**: 77.1% missing → Created `Has_Cabin` flag instead
- **Age**: 19.9% missing → Imputed with median by Title + Pclass
- **Embarked**: Only 2 missing → Filled with mode (most common port)

![Missing Values](images/missing_values.png)

---

### 4. Target Variable Analysis (Survived)

```python
# Count plot
df['Survived'].value_counts()
sns.countplot(x='Survived', data=df)
```

**`value_counts()`** - Counts unique values. Tells us how many survived vs died.

**`plt.bar()`** / **`plt.pie()`** - Creates bar charts and pie charts for visual comparison.

```python
# Pie chart with autopct shows percentages
plt.pie(values, labels=labels, autopct='%1.1f%%', startangle=90, shadow=True)
```

![Survived Distribution](images/survived_distribution.png)

**Interpretation:** 62% died, 38% survived. The dataset is imbalanced (more deaths). Simply predicting "everyone dies" would give 62% accuracy - our models must beat this baseline.

---

### 5. Passenger Class (Pclass) Analysis

```python
df['Pclass'].value_counts().sort_index()
df.groupby('Pclass')['Survived'].mean() * 100  # Survival rate per class
```

**`groupby()`** - Groups data by a category. Combined with `.mean()` gives survival percentage per group.

**Key Insight:** 1st class = 63% survival, 2nd class = 47%, 3rd class = 24%.

![Pclass Analysis](images/pclass_analysis.png)

---

### 6. Gender (Sex) Analysis

```python
df.groupby('Sex')['Survived'].mean() * 100
```

**Finding:** Females = 74% survival, Males = 19% survival. The "women and children first" protocol is clearly visible in the data.

![Sex Analysis](images/sex_analysis.png)

---

### 7. Age Distribution & Skewness

```python
# Histogram with KDE (Kernel Density Estimate)
sns.histplot(df['Age'].dropna(), bins=40, kde=True)

# Statistical measures
df['Age'].skew()    # Skewness: measures asymmetry
df['Age'].kurtosis() # Kurtosis: measures "tailedness"
df['Age'].mean()    # Average age
df['Age'].median()  # Middle value (50th percentile)
df['Age'].std()     # Standard deviation (spread)
```

**📌 Skewness Explained:**
- **Skewness > 0.5** = Right-skewed (tail on right). Mean > Median.
- **Skewness < -0.5** = Left-skewed (tail on left). Mean < Median.
- **Skewness between -0.5 and 0.5** = Approximately symmetric.

**Our Age data:** Skewness = 0.389 (mild right skew). Most passengers are young adults (20-40), with fewer elderly passengers.

**📌 Kurtosis Explained:**
- **Kurtosis > 0** = Leptokurtic (more outliers, peaked)
- **Kurtosis < 0** = Platykurtic (fewer outliers, flat)
- **Kurtosis ≈ 0** = Mesokurtic (normal distribution)

```python
np.sort(df['Age'].dropna())  # Sort ages ascending
# CDF: Cumulative Distribution Function
cdf = np.arange(1, len(sorted_ages)+1) / len(sorted_ages)
```

**Box Plot** (`sns.boxplot()`): Shows median, quartiles (25%, 75%), and outliers as dots beyond whiskers.

**Violin Plot** (`sns.violinplot()`): Combines box plot with KDE - shows distribution shape AND summary statistics.

![Age Analysis](images/age_analysis.png)

---

### 8. Fare Distribution

```python
df['Fare'].skew()  # Result: 4.787 → EXTREME right skew
np.log1p(df['Fare'])  # Log transform to normalize (log1p = log(1+x))
```

**Fare skewness = 4.787** → Most tickets are cheap (< £50), but some are extremely expensive (up to £512). The **log transformation** makes it more normally distributed.

![Fare Analysis](images/fare_analysis.png)

---

### 9. Family Features (SibSp, Parch)

```python
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
```

**Finding:** Small families (2-4 members) had BETTER survival rates than solo travelers. Large families (5+) had WORSE rates.

![Family Features](images/family_features.png)

---

### 10. Embarked (Port of Embarkation)

```python
df['Embarked'].value_counts()
# S = Southampton (72%), C = Cherbourg (19%), Q = Queenstown (9%)
```

Cherbourg passengers had highest survival rate (due to more 1st class passengers from France).

![Embarked Analysis](images/embarked_analysis.png)

---

### 11. Correlation Matrix

```python
# Calculate correlation between numeric features
df[['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']].corr()

# Visualize with heatmap
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0)
```

**`corr()`** - Calculates Pearson correlation coefficient (-1 to +1):
- **+1.0**: Perfect positive (both increase together)
- **0.0**: No linear relationship
- **-1.0**: Perfect negative (one increases, other decreases)

**`sns.heatmap()`** - Color-coded matrix where red = positive, blue = negative correlation.

![Correlation Heatmap](images/correlation_heatmap.png)

**Key correlations with Survival:**
- **Pclass (-0.338)**: Higher class = better survival (negative because class 1=best, class 3=worst)
- **Fare (+0.257)**: Paid more = better survival
- **Sex** (not shown in numeric): Women survived at dramatically higher rates

---

### 12. Bivariate & Multivariate Analysis

```python
# Survival by Pclass and Sex combined
df.groupby(['Pclass', 'Sex'])['Survived'].mean().unstack() * 100

# Pairplot - all numeric features colored by survival
sns.pairplot(df, vars=['Age', 'Fare', 'Pclass'], hue='Survived')
```

**`groupby(['col1', 'col2'])`** - Multi-level grouping to find interaction effects.

**`sns.pairplot()`** - Creates a grid of scatter plots for all feature pairs, colored by target. Diagonal shows distribution per class.

![Survival by Groups](images/survival_by_groups.png)

![Pairplot](images/pairplot.png)

---

### 13. Feature Engineering

```python
# Extract title from name
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
# Map to standardized titles
title_map = {'Mr':'Mr','Miss':'Miss','Mrs':'Mrs','Master':'Master',
             'Dr':'Rare','Rev':'Rare','Col':'Rare','Major':'Rare',
             'Mlle':'Miss','Ms':'Miss','Mme':'Mrs', ...}
df['Title'] = df['Title'].map(title_map).fillna('Rare')

# Family features
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

# Cabin flag
df['HasCabin'] = df['Cabin'].notna().astype(int)
```

**`.str.extract()`** - Uses regex to extract patterns from text. Here it finds the title (Mr, Mrs, Miss) from passenger names.

**`.map()`** - Maps values from one set to another. Groups rare titles into "Rare" category.

**`.notna()`** - Checks for non-null values. Returns True/False which `.astype(int)` converts to 1/0.

![Engineered Features](images/engineered_features.png)

![Age Imputation](images/age_imputation.png)

---

## 🤖 Machine Learning (`Titanic_ML.ipynb`)

### Preprocessing Functions

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
```

**`train_test_split()`** - Splits data into training (80%) and testing (20%) sets. `stratify=y` ensures same class ratio in both.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
```

**`StandardScaler()`** - Transforms features to mean=0, std=1. Formula: `z = (x - μ) / σ`

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Note: .transform(), NOT .fit_transform()
```

**Important:** Fit scaler ONLY on training data, then transform BOTH train and test sets. This prevents data leakage.

**`LabelEncoder()`** - Converts text categories to numbers: `male` → 1, `female` → 0.

**`pd.get_dummies()`** - One-hot encoding: creates binary columns for each category value.

---

### Models Used (10 Total)

#### How We Evaluate

```python
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report)
```

| Metric | Formula | What It Tells Us |
|--------|---------|------------------|
| **Accuracy** | (TP + TN) / Total | Overall correctness |
| **Precision** | TP / (TP + FP) | Of predicted survivors, how many actually survived |
| **Recall** | TP / (TP + FN) | Of actual survivors, how many did we catch |
| **F1-Score** | 2×(P×R)/(P+R) | Balance between Precision & Recall |
| **ROC-AUC** | Area under ROC curve | How well model separates classes |

Where: TP = True Positive, TN = True Negative, FP = False Positive, FN = False Negative

```python
confusion_matrix(y_true, y_pred)
# Returns: [[TN, FP],
#           [FN, TP]]
classification_report(y_true, y_pred)
# Shows precision, recall, f1 for each class
```

---

### 1. Logistic Regression

```python
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
```

**How it works:** Uses the sigmoid function (S-curve) to convert a linear combination of features into a probability between 0 and 1.

$$P(y=1) = \frac{1}{1 + e^{-(\beta_0 + \beta_1x_1 + ... + \beta_nx_n)}}$$

**Hyperparameters tuned:**
- **`C`** (default=1.0): Inverse of regularization. Smaller C = stronger regularization (simpler model). Tried: 0.001, 0.01, 0.1, 1, 10, 100
- **`solver`**: Algorithm for optimization. `liblinear` (good for small data), `lbfgs` (faster)
- **`penalty`**: L1 (Lasso - can zero out features) or L2 (Ridge - shrinks coefficients)

**Tuning code:**
```python
# Grid search with cross-validation
for C in [0.001, 0.01, 0.1, 1, 10, 100]:
    for penalty in ['l1', 'l2']:
        lr = LogisticRegression(C=C, solver='liblinear', penalty=penalty)
        scores = cross_val_score(lr, X_train, y_train, cv=5, scoring='accuracy')
        # Pick the combination with highest mean accuracy
```

**Tuning result:** Best C = 1.0, solver = lbfgs, penalty = l2 (same as default!)

---

### 2. Decision Tree

```python
from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42)
```

**How it works:** Asks yes/no questions in a tree structure. Each question splits data into purer groups.

**Hyperparameters tuned:**
- **`max_depth`** (default=None): Maximum tree depth. Prevents overfitting. Tried: 3, 5, 7, 10, 15, None
- **`min_samples_split`** (default=2): Min samples to split a node. Higher = simpler tree. Tried: 2, 5, 10, 20
- **`min_samples_leaf`** (default=1): Min samples in a leaf node. Tried: 1, 2, 4, 8
- **`criterion`** (default='gini'): Split quality. 'gini' (impurity) or 'entropy' (information gain)

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'max_depth': [3, 5, 7, 10, 15, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 4, 8],
    'criterion': ['gini', 'entropy']
}
grid = GridSearchCV(DecisionTreeClassifier(), param_grid, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)
best_params = grid.best_params_
```

**Tuning result:** Shows significant improvement over default.

---

### 3. Random Forest

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
```

**How it works:** Creates many decision trees (a "forest") on random data subsets. They vote, majority wins. "Wisdom of the crowd."

**Hyperparameters tuned:**
- **`n_estimators`** (default=100): Number of trees. More = stable but slower. Tried: 100, 200, 300
- **`max_depth`**: Tree depth. Tried: 5, 10, 15, None
- **`min_samples_leaf`**: Tried: 1, 2, 4
- **`max_features`**: Features per tree. `sqrt` (√n) or `log2` (log₂n)

```python
rf_param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, 15, None],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}
rf_grid = GridSearchCV(RandomForestClassifier(n_jobs=-1), rf_param_grid, cv=5, scoring='accuracy')
```

**Why Random Forest often wins:** It's robust to overfitting, handles missing data, gives feature importance, and doesn't need scaling.

---

### 4. Extra Trees

```python
from sklearn.ensemble import ExtraTreesClassifier

et = ExtraTreesClassifier(n_estimators=200, max_depth=15, random_state=42)
```

**How it works:** Like Random Forest but MORE random. Instead of finding the optimal split point, it picks a RANDOM split point. More randomness = less overfitting.

---

### 5. Gradient Boosting

```python
from sklearn.ensemble import GradientBoostingClassifier

gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3)
```

**How it works:** Builds trees SEQUENTIALLY. Each new tree corrects the mistakes of all previous trees combined.

**Hyperparameters tuned:**
- **`learning_rate`** (default=0.1): Step size. Lower = better but needs more trees. Tried: 0.01, 0.05, 0.1, 0.2
- **`n_estimators`**: Number of boosting stages. Tried: 100, 200
- **`max_depth`**: Usually shallow (3-5) for boosting. Tried: 3, 5, 7
- **`subsample`**: Fraction of data per tree. Tried: 0.8, 1.0

---

### 6. AdaBoost

```python
from sklearn.ensemble import AdaBoostClassifier

ada = AdaBoostClassifier(n_estimators=100, learning_rate=1.0, random_state=42)
```

**How it works:** Gives more weight to misclassified samples, forcing the next model to focus on hard cases. Like extra homework on subjects you failed.

---

### 7. Support Vector Machine (SVM)

```python
from sklearn.svm import SVC

svm = SVC(C=10, gamma=0.1, kernel='rbf', probability=True, random_state=42)
```

**How it works:** Finds the BEST separating line with the MAXIMUM MARGIN (widest gap) between classes.

**Hyperparameters tuned:**
- **`C`**: Regularization. High C = strict classification (might overfit). Tried: 0.1, 1, 10, 100
- **`gamma`**: How far a point's influence reaches. High = local influence only. Tried: 0.001, 0.01, 0.1, 1, 'scale', 'auto'
- **`kernel`**: Boundary shape. `linear`, `rbf` (curved), `poly` (polynomial)

**Note:** SVM REQUIRES feature scaling (StandardScaler).

---

### 8. K-Nearest Neighbors (KNN)

```python
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=11, weights='distance', p=1)
```

**How it works:** Looks at the K most similar passengers and votes based on their outcome. "Show me your neighbors, I'll predict your fate."

**Hyperparameters tuned:**
- **`n_neighbors`** (K): How many neighbors? Small = sensitive, Large = smooth. Tried: 3, 5, 7, 9, 11, 13, 15
- **`weights`**: `uniform` (equal vote) vs `distance` (closer = more weight)
- **`p`**: Distance metric. p=1 (Manhattan), p=2 (Euclidean)

---

### 9. Gaussian Naive Bayes

```python
from sklearn.naive_bayes import GaussianNB

nb = GaussianNB()
```

**How it works:** Uses Bayes' Theorem assuming all features are independent. Despite this "naive" assumption being false, it works surprisingly well.

$$P(Survived | Features) = \frac{P(Features | Survived) \times P(Survived)}{P(Features)}$$

---

### 10. Neural Network (MLP Classifier)

```python
from sklearn.neural_network import MLPClassifier

mlp = MLPClassifier(hidden_layer_sizes=(100, 50), activation='relu',
                     alpha=0.001, max_iter=1000, random_state=42)
```

**How it works:** Mimics the brain - neurons connected in layers. Input → Hidden layers (learn patterns) → Output prediction.

**Hyperparameters tuned:**
- **`hidden_layer_sizes`**: Network structure. Tried: (50,), (100,), (50, 25), (100, 50)
- **`activation`**: `relu` (most common) or `tanh`
- **`alpha`**: L2 regularization. Tried: 0.0001, 0.001, 0.01
- **`learning_rate`**: `constant` vs `adaptive` (slows down near optimum)

---

### Cross-Validation

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

# 5-fold cross-validation
scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
# Returns: array of 5 accuracy scores (1 per fold)
# cv_mean = scores.mean()  # Average accuracy
# cv_std = scores.std()    # Variation across folds
```

**What it does:** Splits training data into 5 parts. Trains on 4, tests on 1. Repeats 5 times. Average = more honest performance estimate.

---

### Visual Comparison

```python
# ROC Curve - plots True Positive Rate vs False Positive Rate
from sklearn.metrics import roc_curve, roc_auc_score

fpr, tpr, _ = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)
plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
```

**ROC-AUC Interpretation:**
- **0.5**: Random guessing (diagonal line)
- **0.7-0.8**: Acceptable discrimination
- **0.8-0.9**: Excellent discrimination
- **0.9-1.0**: Outstanding (rare in practice)

![Model Comparison](images/model_comparison.png)

![ROC Curves](images/roc_curves.png)

![Feature Importance](images/feature_importance.png)

---

## 🏆 Results Summary

| Rank | Model | Accuracy | F1-Score | ROC-AUC |
|------|-------|----------|----------|---------|
| Top results vary by run - check executed notebook for exact numbers |

**Why ensemble methods (Random Forest, Gradient Boosting) typically win:**
1. They combine multiple weak models into one strong model
2. They're robust to overfitting
3. They handle mixed data types (numeric + categorical) well
4. They capture non-linear relationships automatically

---

## 📊 Key Functions Reference

### pandas Functions
| Function | Purpose | Example |
|----------|---------|---------|
| `pd.read_csv()` | Load CSV file | `df = pd.read_csv('file.csv')` |
| `df.head(n)` | View first n rows | `df.head(10)` |
| `df.info()` | Data types & null counts | `df.info()` |
| `df.describe()` | Statistical summary | `df.describe()` |
| `df.isnull().sum()` | Count missing values | `df.isnull().sum()` |
| `df['col'].value_counts()` | Count unique values | `df['Sex'].value_counts()` |
| `df.groupby('col')['target'].mean()` | Group averages | `df.groupby('Sex')['Survived'].mean()` |
| `pd.cut()` | Bin numeric data | `pd.cut(df['Age'], bins=[0,18,60,100])` |
| `pd.get_dummies()` | One-hot encoding | `pd.get_dummies(df['Embarked'])` |

### scikit-learn Functions
| Function | Purpose | Example |
|----------|---------|---------|
| `train_test_split()` | Split train/test | `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)` |
| `StandardScaler()` | Normalize features | `scaler.fit_transform(X_train)` |
| `LabelEncoder()` | Encode categories | `le.fit_transform(df['Sex'])` |
| `cross_val_score()` | Cross-validation | `cross_val_score(model, X, y, cv=5)` |
| `GridSearchCV()` | Hyperparameter search | `GridSearchCV(model, param_grid, cv=5)` |
| `confusion_matrix()` | Error analysis | `confusion_matrix(y_test, y_pred)` |
| `classification_report()` | Detailed metrics | `classification_report(y_test, y_pred)` |
| `roc_curve()` | ROC data | `fpr, tpr, _ = roc_curve(y_test, y_prob)` |
| `roc_auc_score()` | AUC score | `roc_auc_score(y_test, y_prob)` |

### Visualization Functions (matplotlib/seaborn)
| Function | Best For | Example |
|----------|----------|---------|
| `plt.bar()` | Comparing categories | `plt.bar(x, height)` |
| `plt.hist()` | Distribution of 1 variable | `plt.hist(df['Age'])` |
| `plt.pie()` | Proportions | `plt.pie(sizes, labels=labels)` |
| `plt.boxplot()` | Outlier detection | `plt.boxplot(df['Fare'])` |
| `sns.histplot(kde=True)` | Distribution + smooth curve | `sns.histplot(df['Age'], kde=True)` |
| `sns.violinplot()` | Distribution + box plot | `sns.violinplot(x=df['Age'])` |
| `sns.heatmap()` | Correlation matrix | `sns.heatmap(df.corr(), annot=True)` |
| `sns.pairplot()` | Multi-feature scatter plots | `sns.pairplot(df, hue='Survived')` |
| `sns.barplot()` | Group averages | `sns.barplot(x='Pclass', y='Survived', data=df)` |

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/amitdey/Titanic-Data-Preduction-using-OPENCODE.git
cd Titanic-Data-Preduction-using-OPENCODE

# 2. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn nbformat jupyter

# 3. Open notebooks
jupyter notebook Data_Study.ipynb    # Step 1: Exploratory Data Analysis
jupyter notebook Titanic_ML.ipynb    # Step 2: Machine Learning Pipeline
```

---

## 📝 About OPENCODE

This project was built entirely using [OPENCODE](https://opencode.ai) - an AI-powered CLI tool that helps with software engineering tasks. All code, analysis, and documentation were generated through OPENCODE's interactive interface.

---

## 👨‍💻 Author

**Amit Dey**

---

## 📄 License

This project is for educational purposes.
