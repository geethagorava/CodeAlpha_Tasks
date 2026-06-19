import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(r"C:\Users\Geetha Gorava\OneDrive\Desktop\Unemployment in India.xls")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset information
print("\nShape of Dataset:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

# Average unemployment rate by region
avg_unemployment = df.groupby('Region')[' Estimated Unemployment Rate (%)'].mean()

print("\nAverage Unemployment Rate by Region:")
print(avg_unemployment)

# Plot
avg_unemployment.sort_values(ascending=False).head(10).plot(
    kind='bar',
    figsize=(10,5)
)

plt.title("Top 10 Regions by Average Unemployment Rate")
plt.xlabel("Region")
plt.ylabel("Unemployment Rate (%)")
plt.show()