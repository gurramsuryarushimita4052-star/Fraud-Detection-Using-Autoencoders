import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

# Display first five rows
print("First 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Count normal and fraudulent transactions
print("\nTransaction Distribution:")
print(df["Class"].value_counts())

# Fraud percentage
fraud_percentage = df["Class"].mean() * 100

print("\nFraud Percentage:", fraud_percentage)

# Plot transaction distribution
plt.figure(figsize=(6, 4))

sns.countplot(x="Class", data=df)

plt.title("Normal vs Fraudulent Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Count")

plt.show()

# Transaction amount distribution
plt.figure(figsize=(8, 4))

sns.histplot(df["Amount"], bins=50, kde=True)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.show()