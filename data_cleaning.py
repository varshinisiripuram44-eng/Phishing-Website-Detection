import pandas as pd

# Load dataset
data = pd.read_csv("phishing.csv")

# Remove unnecessary column
data.drop("Index", axis=1, inplace=True)

# Check for missing values
print("Missing values:\n", data.isnull().sum())

# Save cleaned data
data.to_csv("cleaned_phishing.csv", index=False)

print("Data cleaning completed")
