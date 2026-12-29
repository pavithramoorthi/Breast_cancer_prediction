# Breast Cancer Classification using ANN

# Step 1: Import Libraries

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


# Step 2: Load Dataset

data = pd.read_csv("breast_cancer.csv")

print("Dataset Loaded Successfully")

print(data.head())


# Step 3: Separate Features and Target

X = data.drop("target", axis=1)

y = data["target"]


# Step 4: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Step 5: Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)


# Step 6: Build ANN Model

model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation='relu',
    solver='adam',
    max_iter=1000,
    random_state=42,
    early_stopping=True
)


# Step 7: Train the Model

model.fit(X_train, y_train)

print("\nANN Model Trained Successfully!")


# Step 8: Make Predictions

y_pred = model.predict(X_test)


# Step 9: Calculate Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")


# Step 10: Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")

print(cm)


# Step 11: Classification Report

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Malignant", "Benign"]
))


# Step 12: Test New Prediction

sample = X_test[0].reshape(1, -1)

prediction = model.predict(sample)

if prediction[0] == 0:

    print("\nPrediction: Malignant")

else:

    print("\nPrediction: Benign")