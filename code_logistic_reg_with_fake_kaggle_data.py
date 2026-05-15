# Logistic Regression using External CSV Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

from google.colab import files

# Upload dataset
uploaded = files.upload()

# Read CSV
df = pd.read_csv(list(uploaded.keys())[0])

# Fix column names
df.columns = ["Date", "Price"]

print("Original Dataset:")
print(df.head())

# Convert Date column into datetime
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Remove invalid rows
df = df.dropna()

# Convert dates into numbers
df["Date_num"] = (df["Date"] - df["Date"].min()).dt.days

# Create classification labels
# If price > average price = 1
# Else = 0

average_price = df["Price"].mean()

df["Target"] = (df["Price"] > average_price).astype(int)

# Input and Output
X = df[["Date_num"]].values
y = df["Target"].values

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression Model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nPredictions:")
print(y_pred)

print("\nAccuracy:")
print(accuracy)

# Logistic Curve
X_curve = np.linspace(X.min(), X.max(), 300).reshape(-1,1)
Y_curve = model.predict_proba(X_curve)[:,1]

# Plot
plt.figure(figsize=(8,6))

plt.scatter(X, y, color='blue', label='Actual Data')

plt.plot(X_curve, Y_curve, color='red',
         linewidth=2, label='Logistic Curve')

plt.title("Logistic Regression using CSV Dataset")
plt.xlabel("Days")
plt.ylabel("Probability")
plt.legend()
plt.grid(True)

plt.show()

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))