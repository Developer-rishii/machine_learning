# Classification Evaluation Metrics in Scikit-Learn

## 1. Import Required Libraries

```python
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
```

---

## 2. Binary Classification Example

### Actual Values

```python
y_true = [
    0, 1, 0, 1, 1,
    1, 0, 1, 1, 0,
    1, 1, 0, 0, 0
]
```

### Predicted Values

```python
y_pred = [
    1, 1, 0, 0, 1,
    1, 1, 1, 1, 0,
    1, 1, 0, 0, 1
]
```

---

## Confusion Matrix

```python
confusion_matrix(y_true, y_pred)
```

---

## Number of Samples

```python
len(y_true)
```

---

## Accuracy Score

```python
accuracy_score(
    y_true,
    y_pred
)
```

---

## Precision Score

```python
precision_score(
    y_true,
    y_pred
)
```

---

## Recall Score

```python
recall_score(
    y_true,
    y_pred
)
```

---

## F1 Score

```python
f1_score(
    y_true,
    y_pred
)
```

---

## Extract TN, FP, FN, TP

```python
tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred
).ravel()

print("True Negative :", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive :", tp)
```

---

# 3. Multi-Class Classification Example

### Actual Labels

```python
y_true1 = [
    0, 1, 2, 1, 2,
    1, 0, 1, 1, 2,
    1, 1, 0, 2, 0
]
```

### Predicted Labels

```python
y_pred1 = [
    1, 1, 2, 0, 1,
    2, 1, 2, 1, 0,
    1, 1, 2, 2, 1
]
```

---

## Multi-Class Confusion Matrix

```python
confusion_matrix(
    y_true1,
    y_pred1
)
```

---

## Multi-Class Accuracy

```python
accuracy_score(
    y_true1,
    y_pred1
)
```

---

## Precision Score (Micro Average)

```python
precision_score(
    y_true1,
    y_pred1,
    average='micro'
)
```

### Formula

```bash
Micro Precision =
Total True Positives /
(Total True Positives + Total False Positives)
```

---

## Precision Score (Macro Average)

```python
precision_score(
    y_true1,
    y_pred1,
    average='macro'
)
```

### Formula

```bash
Macro Precision =
Average of Precision of All Classes
```

---

## Precision Score (Weighted Average)

```python
precision_score(
    y_true1,
    y_pred1,
    average='weighted'
)
```

### Formula

```bash
Weighted Precision =
Weighted Average of Class Precisions
```

---

# 4. Visualization

## Scatter Plot of Actual vs Predicted Values

```python
import matplotlib.pyplot as plt

plt.scatter(
    y_true,
    y_pred
)

plt.xlabel("Actual")

plt.ylabel("Predicted")

plt.title(
    "Actual vs Predicted Values"
)

plt.show()
```

---

# Required Packages

```bash
pip install scikit-learn
pip install matplotlib
pip install numpy
```

---

# Evaluation Metrics Summary

```bash
Accuracy  = (TP + TN) / Total Samples

Precision = TP / (TP + FP)

Recall    = TP / (TP + FN)

F1 Score  = 2 * (Precision * Recall)
            ------------------------
             Precision + Recall
```

---

# Workflow

```bash
1. Define Actual Labels
2. Define Predicted Labels
3. Generate Confusion Matrix
4. Calculate Accuracy
5. Calculate Precision
6. Calculate Recall
7. Calculate F1 Score
8. Extract TN, FP, FN, TP
9. Evaluate Multi-Class Metrics
10. Visualize Results
```

---

# Concepts Covered

```bash
Confusion Matrix
Accuracy Score
Precision Score
Recall Score
F1 Score
Binary Classification
Multi-Class Classification
Micro Average
Macro Average
Weighted Average
Performance Evaluation
```

---

# Expected Outputs

```bash
Binary Classification:
- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1 Score
- TN, FP, FN, TP

Multi-Class Classification:
- Confusion Matrix
- Accuracy
- Precision (Micro)
- Precision (Macro)
- Precision (Weighted)
```
