# Naive Bayes Classification - Play Tennis Dataset

## 1. Import Libraries and Load Dataset

```python
import pandas as pd
import numpy as np
import joblib

df = pd.read_csv("PlayTennis.csv")

df.head()
```

---

## Dataset Information

```python
df.describe()

df.isnull().sum()

df.shape
```

---

## 2. Prepare Independent and Dependent Variables

```python
X = df.iloc[:, 0:4]

y = df.iloc[:, -1]

print(X.head())
print(y.head())
```

---

## 3. Split Dataset into Training and Testing Sets

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2
)
```

---

## 4. Build Naive Bayes Model

```python
from sklearn.naive_bayes import GaussianNB

clf = GaussianNB()

clf.fit(x_train, y_train)

y_pred = clf.predict(x_test)
```

> Note: GaussianNB requires numerical input. Since the PlayTennis dataset contains categorical values, One-Hot Encoding must be applied before training.

---

## 5. Apply One-Hot Encoding

```python
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(
    sparse_output=False,
    dtype=int
)

x_new = ohe.fit_transform(X)

print(x_new)
```

---

## 6. Train Model on Encoded Data

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x_new,
    y,
    test_size=0.2,
    random_state=42
)

from sklearn.naive_bayes import GaussianNB

clf = GaussianNB()

clf.fit(x_train, y_train)

y_pred = clf.predict(x_test)
```

---

## 7. Model Evaluation

```python
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

print("Accuracy Score:",
      accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Precision Score:",
      precision_score(y_test, y_pred, pos_label='yes'))

print("Recall Score:",
      recall_score(y_test, y_pred, pos_label='yes'))

print("F1 Score:",
      f1_score(y_test, y_pred, pos_label='yes'))
```

---

## 8. Save the Trained Model

```python
import joblib

joblib.dump(clf, "model.pkl")
```

---

## Load Saved Model

```python
import joblib

model = joblib.load("model.pkl")

prediction = model.predict(x_test)

print(prediction)
```

---

## Required Packages

```bash
pip install pandas numpy scikit-learn joblib
```

---

## Dataset File

```bash
PlayTennis.csv
```

---

## Output Files

```bash
model.pkl
```

---

## Workflow

```bash
1. Load Dataset
2. Explore Dataset
3. Prepare Features and Target
4. Apply One-Hot Encoding
5. Split Dataset
6. Train Gaussian Naive Bayes Model
7. Evaluate Model
8. Save Trained Model
9. Load Model for Future Predictions
```
