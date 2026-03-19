import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

# Load processed dataset
df = pd.read_csv('data/cleaned_ml_data.csv')
y = df['is_churn']
X = df.drop(columns=['is_churn'])

# Split data using fixed seed for reproducibility
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training XGBoost model...")

# Initialize XGBoost with standard hyperparameters for binary classification
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

# Evaluate performance on test set
y_prob = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_prob)
print(f"Training complete. ROC AUC: {auc:.4f}")

# Serialize model for deployment/comparison
joblib.dump(model, 'models/xgb_model.pkl')
print("Model exported as 'xgb_model.pkl'")
