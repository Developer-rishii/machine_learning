# Linear Regression Implementation using Scikit-Learn

## Importing Libraries

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
```

---

## Generating Random Data

```python
x = np.random.randint(100, size=(25))
y = np.random.randint(100, size=(25))

plt.scatter(x, y)
plt.xlabel('x')
plt.ylabel('y')
plt.show()
```

---

## Implementing Linear Regression on Random Data

```python
from sklearn.linear_model import LinearRegression

lr1 = LinearRegression()

x_train = x.reshape(-1, 1)
y_train = y.reshape(-1, 1)

lr1.fit(x_train, y_train)

print("Coefficient:", lr1.coef_)
print("Intercept:", lr1.intercept_)

y_pred = lr1.predict(x_train)

print(y_pred)
```

---

## Loading Dataset

```python
df = pd.read_excel('placement.xlsx')

print(df.shape)
print(df.head())
```

---

## Data Visualization

```python
plt.scatter(df['cgpa'], df['package'])
plt.xlabel('cgpa')
plt.ylabel('package')
plt.show()
```

---

## Preparing Features and Target

```python
x = df[['cgpa']].values
y = df[['package']].values

print(x.shape)
print(y.shape)

x = x.reshape(-1, 1)
y = y.reshape(-1, 1)
```

---

## Train-Test Split

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.3,
    random_state=2
)
```

---

## Training Linear Regression Model

```python
from sklearn.linear_model import LinearRegression

lr2 = LinearRegression()

lr2.fit(x_train, y_train)

print("Coefficient:", lr2.coef_)
print("Intercept:", lr2.intercept_)
```

---

## Making Predictions

```python
y_pred = lr2.predict(x_test)

print(y_pred)
```

---

## Visualizing Regression Line

```python
plt.scatter(x, y)
plt.xlabel('cgpa')
plt.ylabel('package')

plt.plot(
    x_train,
    lr2.predict(x_train),
    color='red'
)

plt.show()
```

---

## Model Evaluation

```python
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))

print("R2 Score:", r2_score(y_test, y_pred))
```
