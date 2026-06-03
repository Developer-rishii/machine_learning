# Random Forest Classification - Wine Quality Dataset

## 1. Install Required Package

```bash
pip install pydotplus
```

---

## 2. Import Libraries

```python
import pandas as pd

from sklearn.tree import (
    DecisionTreeClassifier,
    export_graphviz
)

from sklearn.ensemble import (
    RandomForestClassifier
)

from sklearn import tree

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import (
    StandardScaler
)

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve
)

from io import StringIO
from IPython.display import Image

import pydotplus
```

---

## 3. Load Dataset

```python
data = pd.read_csv(
    "winequality-red.csv"
)

data
```

---

## Dataset Information

```python
data.describe()
```

---

## 4. Create Features and Target

```python
X = data.drop(
    columns='quality'
)

y = data['quality']
```

---

## 5. Split Dataset

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=2
)
```

---

# Decision Tree Classification

## Train Basic Decision Tree

```python
clf = DecisionTreeClassifier(
    min_samples_split=2
)

clf.fit(
    x_train,
    y_train
)
```

---

## Evaluate Decision Tree

```python
print(
    "Decision Tree Accuracy:",
    clf.score(
        x_test,
        y_test
    )
)
```

---

## Train Optimized Decision Tree

```python
clf2 = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=24,
    min_samples_leaf=1
)

clf2.fit(
    x_train,
    y_train
)
```

---

## Evaluate Optimized Decision Tree

```python
print(
    "Optimized Decision Tree Accuracy:",
    clf2.score(
        x_test,
        y_test
    )
)
```

---

# Random Forest Classification

## Train Initial Random Forest

```python
rand_clf = RandomForestClassifier(
    random_state=6
)

rand_clf.fit(
    x_train,
    y_train
)
```

---

## Evaluate Random Forest

```python
print(
    "Random Forest Accuracy:",
    rand_clf.score(
        x_test,
        y_test
    )
)
```

---

# Hyperparameter Tuning Using GridSearchCV

## Define Parameter Grid

```python
grid_param = {

    "n_estimators": [
        90,
        100,
        115,
        130
    ],

    "criterion": [
        "gini",
        "entropy"
    ],

    "max_depth": range(
        2,
        20,
        1
    ),

    "min_samples_leaf": range(
        1,
        10,
        1
    ),

    "min_samples_split": range(
        2,
        10,
        1
    ),

    "max_features": [
        "auto",
        "log2"
    ]
}
```

---

## Perform Grid Search

```python
grid_search = GridSearchCV(
    estimator=rand_clf,
    param_grid=grid_param,
    cv=5,
    n_jobs=-1
)

grid_search.fit(
    x_train,
    y_train
)
```

---

## Best Parameters

```python
print(
    grid_search.best_params_
)
```

---

# Train Optimized Random Forest

## Create Model with Best Parameters

```python
rand_clf = RandomForestClassifier(

    criterion='entropy',

    max_depth=12,

    max_features='log2',

    min_samples_leaf=1,

    min_samples_split=5,

    n_estimators=90,

    random_state=6
)
```

---

## Train Model

```python
rand_clf.fit(
    x_train,
    y_train
)
```

---

## Evaluate Optimized Model

```python
print(
    "Optimized Random Forest Accuracy:",
    rand_clf.score(
        x_test,
        y_test
    )
)
```

---

# Alternative Parameter Grid

```python
grid_param = {

    "n_estimators": [
        90,
        100,
        115
    ],

    "criterion": [
        "gini",
        "entropy"
    ],

    "min_samples_leaf": [
        1,
        2,
        3,
        4,
        5
    ],

    "min_samples_split": [
        4,
        5,
        6,
        7,
        8
    ],

    "max_features": [
        "auto",
        "log2"
    ]
}
```

---

# Optional Performance Metrics

## Accuracy

```python
y_pred = rand_clf.predict(
    x_test
)

print(
    "Accuracy:",
    accuracy_score(
        y_test,
        y_pred
    )
)
```

---

## Confusion Matrix

```python
print(
    confusion_matrix(
        y_test,
        y_pred
    )
)
```

---

# Dataset Used

```bash
winequality-red.csv
```

---

# Required Packages

```bash
pip install pandas
pip install numpy
pip install scikit-learn
pip install matplotlib
pip install pydotplus
pip install ipython
```

---

# Workflow

```bash
1. Load Wine Quality Dataset
2. Explore Dataset
3. Split Features and Target
4. Train Decision Tree
5. Evaluate Decision Tree
6. Train Random Forest
7. Evaluate Random Forest
8. Tune Hyperparameters using GridSearchCV
9. Train Optimized Random Forest
10. Compare Model Performance
```

---

# Concepts Covered

```bash
Decision Tree Classifier
Random Forest Classifier
Bagging Ensemble Method
Hyperparameter Tuning
GridSearchCV
Model Evaluation
Feature Importance
Classification Accuracy
```
