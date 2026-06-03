# Clustering Analysis using Iris Dataset

## 1. Import Required Libraries

```python
import numpy as np
import pandas as pd
```

---

## 2. Load Dataset

```python
df = pd.read_csv('iris-data.csv')

df
```

---

## 3. Create Feature Matrix

```python
X = df.drop(
    columns='class',
    axis=1
)

X.head()
```

---

# K-Means Clustering

## Import KMeans

```python
from sklearn.cluster import KMeans
```

---

## Train K-Means Model

```python
km = KMeans(
    n_clusters=3,
    random_state=1
)

km.fit(X)
```

---

## Cluster Labels

```python
km.labels_
```

---

## Cluster Centers

```python
km.cluster_centers_
```

---

## Visualize Clusters (Sepal Features)

```python
import matplotlib.pyplot as plt

plt.scatter(
    X['sepal length'],
    X['sepal width'],
    c=km.labels_
)

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")

plt.show()
```

---

## Visualize Clusters (Petal Features)

```python
plt.scatter(
    X['petal length'],
    X['petal width'],
    c=km.labels_
)

plt.xlabel("Petal Length")
plt.ylabel("Petal Width")

plt.show()
```

---

# Elbow Method

## Find Optimal Number of Clusters

```python
inertia_scores = []

for i in range(1, 21):

    k = KMeans(
        n_clusters=i
    )

    k.fit(X)

    inertia_scores.append(
        k.inertia_
    )
```

---

## Plot Elbow Curve

```python
x_labels = range(1, 21)

plt.plot(
    x_labels,
    inertia_scores,
    marker='o'
)

plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")

plt.show()
```

---

# Agglomerative Hierarchical Clustering

## Import Agglomerative Clustering

```python
from sklearn.cluster import AgglomerativeClustering
```

---

## Train Agglomerative Model

```python
cluster = AgglomerativeClustering(
    n_clusters=3
).fit(X)
```

---

## Cluster Labels

```python
cluster.labels_
```

---

## Visualize Agglomerative Clusters

```python
plt.scatter(
    X['sepal length'],
    X['sepal width'],
    c=cluster.labels_
)

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")

plt.show()
```

---

# Compare K-Means and Agglomerative Clustering

## Confusion Matrix

```python
from sklearn.metrics import confusion_matrix

confusion_matrix(
    km.labels_,
    cluster.labels_
)
```

---

## Create Comparison DataFrame

```python
comparison_df = pd.DataFrame({

    'KMeans': km.labels_,

    'Agglomerative': cluster.labels_

})

comparison_df
```

---

# Hierarchical Clustering Dendrogram

## Import Hierarchy Library

```python
import scipy.cluster.hierarchy as sch
```

---

## Plot Dendrogram

```python
dendrogram = sch.dendrogram(

    sch.linkage(
        X,
        method='ward'
    )

)

plt.title("Dendrogram")
plt.xlabel("Samples")
plt.ylabel("Distance")

plt.show()
```

---

# Combined Visualization

## Compare Both Clustering Techniques

```python
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)

plt.scatter(
    X['sepal length'],
    X['sepal width'],
    c=km.labels_
)

plt.title("K-Means (Sepal)")

# --------------------------

plt.subplot(2, 2, 2)

plt.scatter(
    X['sepal length'],
    X['sepal width'],
    c=cluster.labels_
)

plt.title("Agglomerative (Sepal)")

# --------------------------

plt.subplot(2, 2, 3)

plt.scatter(
    X['petal length'],
    X['petal width'],
    c=km.labels_
)

plt.title("K-Means (Petal)")

# --------------------------

plt.subplot(2, 2, 4)

plt.scatter(
    X['petal length'],
    X['petal width'],
    c=cluster.labels_
)

plt.title("Agglomerative (Petal)")

plt.tight_layout()

plt.show()
```

---

# Required Packages

```bash
pip install pandas
pip install numpy
pip install matplotlib
pip install scikit-learn
pip install scipy
```

---

# Dataset File

```bash
iris-data.csv
```

---

# Workflow

```bash
1. Load Iris Dataset
2. Remove Target Column
3. Apply K-Means Clustering
4. Visualize Clusters
5. Find Optimal Clusters using Elbow Method
6. Apply Agglomerative Clustering
7. Compare Cluster Labels
8. Create Confusion Matrix
9. Plot Dendrogram
10. Compare Both Clustering Algorithms
```

---

# Concepts Covered

```bash
K-Means Clustering
Cluster Centers
Elbow Method
Inertia
Hierarchical Clustering
Agglomerative Clustering
Dendrogram
Cluster Comparison
Unsupervised Learning
Data Visualization
```

---

# Expected Output

```bash
Number of Clusters: 3

Algorithms Used:
- K-Means Clustering
- Agglomerative Clustering

Visual Outputs:
- Scatter Plot (Sepal Features)
- Scatter Plot (Petal Features)
- Elbow Curve
- Dendrogram
- Cluster Comparison Plots
```
