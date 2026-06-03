# Data Preprocessing Practice

## Load Dataset

```python
import pandas as pd

df = pd.read_csv('data_science_job.csv')

df.tail()
df
df.info()
```

---

## Filtering Data

```python
df[df['gender'] == 'Male']
```

---

## Finding Minimum and Maximum Experience

```python
min(df['experience'])
max(df['experience'])
```

---

## Removing Missing Values

```python
df2 = df.dropna(axis=0)

df2.shape
```

---

## Count Gender Values

```python
df['gender'].value_counts()
```

---

## Handling Missing Values Using SimpleImputer

```python
import numpy as np
from sklearn.impute import SimpleImputer

imp_mean = SimpleImputer(
    missing_values=np.nan,
    strategy='mean'
)

imp_mean.fit([
    [7, 2, 3],
    [4, np.nan, 6],
    [10, 5, 9]
])

X = [
    [np.nan, 2, 3],
    [4, np.nan, 6],
    [10, np.nan, 9]
]

print(imp_mean.transform(X))
```

---

## Creating Sample Dataset

```python
country = ['India', 'USA', 'UK', 'Canada', 'Germany']
age = [23, 35, 29, 41, 'nan']
salary = [25000, 70000, 'nan', 48000, 72000]

df_data = pd.DataFrame({
    'Country': country,
    'Age': age,
    'Salary': salary
})

df_data
```

---

## Creating Purchase Dataset

```python
purchase = ['No', 'Yes', 'No', 'No', 'Yes']

df_purchase = pd.DataFrame(
    purchase,
    columns=['Purchase']
)

df_purchase
```

---

## Creating and Merging DataFrames

```python
df_data1 = pd.DataFrame({
    'Country': country,
    'Purchase': purchase
})

Country_data = df_data.merge(
    df_data1,
    how='inner',
    on='Country'
)

Country_data
```

---

## Saving Dataset to CSV

```python
Country_data.to_csv(
    'country_dataset.csv',
    index=False
)
```

---

## Exploring Dataset

```python
Country_data['Purchase'].value_counts()

Country_data[
    Country_data['Purchase'] == 'Yes'
]

Country_data.value_counts()
```

---

## Loading Saved Dataset

```python
df2 = pd.read_csv('country_dataset.csv')

df2.shape
df2
```

---

## Checking Missing Values

```python
df2.isnull().sum()
```

````

### Output File

- `data_science_job.csv`
- `country_dataset.csv`

### Libraries Used

```bash
pip install pandas numpy scikit-learn
````
