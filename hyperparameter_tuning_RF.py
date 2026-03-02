import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

# Load dataset
df = pd.read_csv('phishing.csv')

# Drop unwanted index column if exists
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

# Separate features and target
X = df.drop('class', axis=1)
y = df['class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest model
rf = RandomForestClassifier(random_state=42)

# Hyperparameter grid (safe & not too heavy)
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

# GridSearchCV
# IMPORTANT: n_jobs=1 (Windows + Python 3.7 safe)
grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring='f1',
    n_jobs=1
)

# Fit grid search
grid.fit(X_train, y_train)

# Best model
best_rf_model = grid.best_estimator_

# Evaluate tuned model
y_pred = best_rf_model.predict(X_test)
f1 = f1_score(y_test, y_pred)

print("\nRandom Forest Hyperparameter Tuning Results:")
print("Best Parameters:", grid.best_params_)
print("Best CV F1 Score:", grid.best_score_)
print("Test F1 Score after tuning:", f1)

# Save tuned Random Forest model
with open('final_rf_model.pkl', 'wb') as file:
    pickle.dump(best_rf_model, file)

print("\nFinal tuned Random Forest model saved as final_rf_model.pkl")
