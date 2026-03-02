import pandas as pd

data = pd.read_csv(r"C:\Users\harsh\OneDrive\Desktop\milestone2\phishing.csv")

print(data.head())
print("Shape:", data.shape)
print("Columns:", data.columns)
