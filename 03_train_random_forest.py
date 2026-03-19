import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Load processed dataset
df = pd.read_csv('data/cleaned_ml_data.csv')
y = df['is_churn']
X = df.drop(columns=['is_churn'])

# Split data with fixed seed for consistency across models
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Random Forest baseline...")

# Initialize Random Forest with 100 estimators
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Quick evaluation
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print(f"ROC AUC Score: {roc_auc_score(y_test, y_prob):.3f}")

# Serialize model for comparison script
joblib.dump(model, 'models/rf_model.pkl')
print("\nModel exported as 'rf_model.pkl'")