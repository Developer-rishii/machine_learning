# Artificial Neural Network (ANN) for MNIST Handwritten Digit Classification

## 1. Install TensorFlow

```bash
pip install tensorflow
```

---

## 2. Import Required Libraries

```python
import tensorflow
from tensorflow import keras

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Dense,
    Flatten
)
```

---

## 3. Load MNIST Dataset

```python
(X_train, y_train), (X_test, y_test) = (
    keras.datasets.mnist.load_data()
)
```

---

## Dataset Information

```python
print(X_train.shape)
print(X_test.shape)

print(y_train)
```

---

## 4. Visualize Sample Image

```python
import matplotlib.pyplot as plt

plt.imshow(X_train[2])
plt.show()
```

---

## 5. Normalize Pixel Values

Pixel values range from **0 to 255**.

Normalize them to **0–1** range.

```python
X_train = X_train / 255

X_test = X_test / 255
```

---

## Check Normalized Data

```python
print(X_train[0])
```

---

## 6. Build ANN Model

### Create Sequential Model

```python
model = Sequential()

model.add(
    Flatten(
        input_shape=(28, 28)
    )
)

model.add(
    Dense(
        128,
        activation='relu'
    )
)

model.add(
    Dense(
        32,
        activation='relu'
    )
)

model.add(
    Dense(
        10,
        activation='softmax'
    )
)
```

---

## Model Summary

```python
model.summary()
```

---

## 7. Compile the Model

```python
model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='Adam',
    metrics=['accuracy']
)
```

---

## 8. Train the Model

```python
history = model.fit(
    X_train,
    y_train,
    epochs=25,
    validation_split=0.2
)
```

---

## 9. Make Predictions

### Predict Probabilities

```python
y_prob = model.predict(
    X_test
)
```

---

### Convert Probabilities to Labels

```python
y_pred = y_prob.argmax(
    axis=1
)

print(y_pred)
```

---

## 10. Evaluate Model Accuracy

```python
from sklearn.metrics import accuracy_score

print(
    "Accuracy:",
    accuracy_score(
        y_test,
        y_pred
    )
)
```

---

## 11. Plot Training and Validation Loss

```python
plt.plot(
    history.history['loss']
)

plt.plot(
    history.history['val_loss']
)

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend([
    "Training Loss",
    "Validation Loss"
])

plt.show()
```

---

## 12. Plot Training and Validation Accuracy

```python
plt.plot(
    history.history['accuracy']
)

plt.plot(
    history.history['val_accuracy']
)

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend([
    "Training Accuracy",
    "Validation Accuracy"
])

plt.show()
```

---

## 13. Test Model on a Single Image

### Display Image

```python
plt.imshow(
    X_test[1]
)

plt.show()
```

---

### Predict Digit

```python
prediction = model.predict(
    X_test[1].reshape(
        1,
        28,
        28
    )
).argmax(axis=1)

print(
    "Predicted Digit:",
    prediction[0]
)
```

---

## Model Architecture

```bash
Input Layer  : 28 x 28 Image
Flatten Layer: 784 Neurons
Hidden Layer 1: 128 Neurons (ReLU)
Hidden Layer 2: 32 Neurons (ReLU)
Output Layer : 10 Neurons (Softmax)
```

---

## Required Packages

```bash
pip install tensorflow
pip install matplotlib
pip install scikit-learn
pip install numpy
```

---

## Dataset Used

```bash
MNIST Handwritten Digits Dataset
Source: keras.datasets.mnist
```

---

## Concepts Covered

```bash
1. Deep Learning
2. Artificial Neural Networks (ANN)
3. Dense Layers
4. ReLU Activation Function
5. Softmax Activation Function
6. Forward Propagation
7. Backpropagation
8. Multi-Class Classification
9. Model Training
10. Validation Split
11. Accuracy Evaluation
12. Prediction on New Data
```

---

## Expected Output

```bash
Training Accuracy   : ~99%
Testing Accuracy    : ~97% - 99%
Classes Predicted   : Digits 0 to 9
```
