# Car Price Prediction using Machine Learning

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load Dataset
df = pd.read_csv(r"C:\Users\Geetha Gorava\OneDrive\Desktop\car_data.csv.xls")

# Display first 5 rows
print("Dataset Preview:")
print(df.head())

# Create a new feature: Car Age
df['Car_Age'] = 2026 - df['Year']

# Drop unnecessary columns
df.drop(['Car_Name', 'Year'], axis=1, inplace=True)

# Convert categorical data into numerical data
df = pd.get_dummies(df, drop_first=True)

# Features and Target
X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Performance")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Example Prediction
sample = X_test.iloc[[0]]
prediction = model.predict(sample)

print("\nPredicted Car Price:", prediction[0])
print("Actual Car Price:", y_test.iloc[0])