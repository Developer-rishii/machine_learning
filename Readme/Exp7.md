# Support Vector Machine (SVM) Classification

## 1. Import Required Libraries

```python
import pandas as pd
import numpy as np
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix
)

import matplotlib.pyplot as plt
from scipy import stats

sns.set()
```

---

## 2. Working with a Perfectly Linear Dataset

### Generate Dataset

```python
from sklearn.datasets import make_blobs

X, y = make_blobs(
    n_samples=50,
    centers=2,
    random_state=0,
    cluster_std=0.6
)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    s=50,
    cmap='winter'
)
```

---

### Train Linear SVM

```python
from sklearn.svm import SVC

model = SVC(
    kernel='linear',
    C=1
)

model.fit(X, y)
```

---

### Plot Decision Boundary Function

```python
def plot_svc_decision_function(
        model,
        ax=None,
        plot_support=True):

    if ax is None:
        ax = plt.gca()

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    x = np.linspace(
        xlim[0],
        xlim[1],
        30
    )

    y = np.linspace(
        ylim[0],
        ylim[1],
        30
    )

    Y, X = np.meshgrid(y, x)

    xy = np.vstack(
        [X.ravel(), Y.ravel()]
    ).T

    P = model.decision_function(
        xy
    ).reshape(X.shape)

    ax.contour(
        X,
        Y,
        P,
        colors='k',
        levels=[-1, 0, 1],
        alpha=0.5,
        linestyles=['--', '-', '--']
    )

    if plot_support:
        ax.scatter(
            model.support_vectors_[:, 0],
            model.support_vectors_[:, 1],
            s=300,
            linewidth=1,
            facecolors='none',
            edgecolors='black'
        )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
```

---

### Visualize Support Vectors

```python
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    s=50,
    cmap='winter'
)

plot_svc_decision_function(model)
```

---

## 3. Almost Linearly Separable Dataset

```python
X, y = make_blobs(
    n_samples=100,
    centers=2,
    random_state=0,
    cluster_std=1.2
)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    s=50,
    cmap='winter'
)
```

---

### Compare Different C Values

```python
X, y = make_blobs(
    n_samples=100,
    centers=2,
    random_state=0,
    cluster_std=0.8
)

fig, ax = plt.subplots(
    1,
    2,
    figsize=(16, 6)
)

for axi, C in zip(
    ax,
    [100.0, 0.99]
):

    model = SVC(
        kernel='linear',
        C=C
    ).fit(X, y)

    axi.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        s=50,
        cmap='winter'
    )

    plot_svc_decision_function(
        model,
        axi
    )

    axi.scatter(
        model.support_vectors_[:, 0],
        model.support_vectors_[:, 1],
        s=300,
        lw=1,
        facecolors='none'
    )

    axi.set_title(
        f'C = {C:.1f}'
    )
```

---

# 4. SVM on Mushroom Dataset

## Load Dataset

```python
data = pd.read_csv(
    'mushrooms.csv'
)

print(data.shape)
```

---

## Select First 500 Records

```python
new_data = data.head(500)

print(new_data.shape)

new_data.head()
```

---

## Encode Categorical Features

```python
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

df3 = pd.DataFrame()

for col in new_data.columns:
    df3[col] = encoder.fit_transform(
        new_data[col]
    )
```

---

## Prepare Features and Target

```python
X = df3.drop(
    columns='Mushroom_quality'
)

y = df3['Mushroom_quality']
```

---

## Train-Test Split

```python
x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    random_state=20
)
```

---

## Train SVM Classifier

```python
from sklearn.svm import SVC

svc = SVC()

svc.fit(
    x_train,
    y_train
)

print(
    "Accuracy:",
    svc.score(
        x_test,
        y_test
    )
)
```

---

# 5. Non-Linear Classification Using Circular Dataset

## Generate Circular Dataset

```python
from sklearn.datasets import make_circles

X, y = make_circles(
    100,
    factor=0.1,
    noise=0.1
)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    s=50,
    cmap='bwr'
)
```

---

## Train Linear Kernel

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20
)

classifier = SVC(
    kernel="linear"
)

classifier.fit(
    X_train,
    y_train.ravel()
)

y_pred = classifier.predict(
    X_test
)

print(
    accuracy_score(
        y_test,
        y_pred
    )
)
```

---

## Plot Decision Boundary

```python
from matplotlib.colors import ListedColormap

zero_one_colourmap = ListedColormap(
    ('blue', 'red')
)
```

```python
plot_decision_boundary(
    X,
    y,
    classifier
)
```

---

# 6. Radial Basis Function (RBF) Kernel

## Train RBF Model

```python
rbf_classifier = SVC(
    kernel="rbf"
)

rbf_classifier.fit(
    X_train,
    y_train
)

y_pred = rbf_classifier.predict(
    X_test
)

print(
    accuracy_score(
        y_test,
        y_pred
    )
)
```

---

## Visualize 3D Transformation

```python
def plot_3d_plot(X, y):

    r = np.exp(
        -(X**2).sum(1)
    )

    ax = plt.subplot(
        projection='3d'
    )

    ax.scatter3D(
        X[:, 0],
        X[:, 1],
        r,
        c=y,
        s=100,
        cmap='bwr'
    )

    ax.set_xlabel('X1')
    ax.set_ylabel('X2')
    ax.set_zlabel('Z')

    return ax
```

```python
plot_3d_plot(X, y)
```

---

## Plot RBF Decision Boundary

```python
plot_decision_boundary(
    X,
    y,
    rbf_classifier
)
```

---

# 7. Polynomial Kernel

## Train Polynomial SVM

```python
poly_classifier = SVC(
    kernel="poly",
    degree=2
)

poly_classifier.fit(
    X_train,
    y_train
)

y_pred = poly_classifier.predict(
    X_test
)

print(
    accuracy_score(
        y_test,
        y_pred
    )
)
```

---

## Plot Polynomial Decision Boundary

```python
plot_decision_boundary(
    X,
    y,
    poly_classifier
)
```

---

# 8. Feature Transformation Example

```python
X_new = np.exp(
    -(X**2)
)

plt.scatter(
    X_new[:, 0],
    X_new[:, 1],
    c=y,
    s=50,
    cmap='bwr'
)
```

---

# Required Packages

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
```

---

# Dataset Files

```bash
mushrooms.csv
```

---

# Concepts Covered

```bash
1. Linear SVM
2. Support Vectors
3. Margin Maximization
4. Soft Margin Classification
5. Kernel Trick
6. RBF Kernel
7. Polynomial Kernel
8. Decision Boundary Visualization
9. Label Encoding
10. Classification Accuracy
```
