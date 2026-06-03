# Decision Tree Classification using Iris Dataset

## Load Required Libraries

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
```

---

## Load the Dataset

```python
df = pd.read_csv("iris-data.csv")

df.head()
```

---

## Dataset Information

```python
df.describe()

df.shape

df.isnull().sum()
```

---

## Create Independent and Dependent Variables

```python
x = df.drop(['class'], axis=1)

y = df[['class']]

print("X Shape:", x.shape)
print("Y Shape:", y.shape)
```

---

## Split Dataset into Training and Testing Sets

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.25,
    random_state=4
)

print("Training Data Shape:", x_train.shape)
print("Testing Data Shape:", x_test.shape)
```

---

## Train Decision Tree Model

```python
from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier(
    criterion='entropy'
)

dt.fit(x_train, y_train)
```

---

## Make Predictions

```python
y_pred = dt.predict(x_test)

print("Model Score:", dt.score(x_test, y_test))
```

---

## Evaluate the Model

```python
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

print("Accuracy Score:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Precision Score:",
      precision_score(y_test, y_pred, average='micro'))

print("Recall Score:",
      recall_score(y_test, y_pred, average='micro'))

print("F1 Score:",
      f1_score(y_test, y_pred, average='micro'))
```

---

## Visualize the Decision Tree

```python
import matplotlib.pyplot as plt
from sklearn import tree

plt.figure(figsize=(12, 8))

tree.plot_tree(dt)

plt.show()
```

---

## Required Packages

```bash
pip install pandas numpy matplotlib scikit-learn
```

---

## Dataset File

```bash
iris-data.csv
```

---

## Expected Workflow

```bash
1. Load Iris Dataset
2. Explore Dataset
3. Split Features and Target
4. Train Decision Tree Classifier
5. Make Predictions
6. Evaluate Performance
7. Visualize Decision Tree
```
