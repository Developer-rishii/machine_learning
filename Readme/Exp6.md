# Logistic Regression Classification

## 1. Import Libraries

```python
import pandas as pd
import numpy as np
import seaborn as sns
```

---

## 2. Load Iris Dataset

```python
df = sns.load_dataset('iris')

df.head()
```

---

## Dataset Information

```python
df.shape

df.describe()

df.isnull().sum()

df['species'].unique()
```

---

## 3. Convert Dataset into Binary Classification

Remove the `setosa` class and keep only:

* versicolor
* virginica

```python
df = df[df['species'] != 'setosa']

df.shape
```

---

## 4. Create Independent and Dependent Variables

```python
X = df.iloc[:, 0:4]

y = df.iloc[:, -1]
```

---

## 5. Train-Test Split

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=4
)
```

---

## 6. Build Logistic Regression Model

```python
from sklearn.linear_model import LogisticRegression

log_reg = LogisticRegression()

log_reg.fit(x_train, y_train)
```

---

## 7. Make Predictions

```python
y_pred = log_reg.predict(x_test)

print(y_pred)
```

---

## 8. Evaluate the Model

```python
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Accuracy Score:",
      accuracy_score(y_test, y_pred))

print("Precision Score:",
      precision_score(
          y_test,
          y_pred,
          pos_label='virginica'
      ))

print("Recall Score:",
      recall_score(
          y_test,
          y_pred,
          pos_label='virginica'
      ))

print("F1 Score:",
      f1_score(
          y_test,
          y_pred,
          pos_label='virginica'
      ))
```

---

## Required Packages

```bash
pip install pandas numpy seaborn scikit-learn matplotlib
```

---

## Datasets Used

```bash
iris (from seaborn)
titanic (from seaborn)
```

---

## Workflow

```bash
1. Load Dataset
2. Explore Dataset
3. Data Cleaning
4. Feature Selection
5. Train-Test Split
6. Train Logistic Regression Model
7. Make Predictions
8. Evaluate Model
9. Build Custom Prediction Class
10. Apply Logistic Regression on Another Dataset
```
