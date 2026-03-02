import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv('phishing.csv')

# Drop unwanted index column if exists
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

# Target column
target_column = 'class'

# Features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest model
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# Save trained model
with open('rf_model.pkl', 'wb') as file:
    pickle.dump(rf_model, file)

print("Random Forest model trained and saved successfully!")
