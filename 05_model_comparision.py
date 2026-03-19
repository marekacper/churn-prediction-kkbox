import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_fscore_support


rf_model = joblib.load('models/rf_model.pkl')
xgb_model = joblib.load('models/xgb_model.pkl')

models = {
    'Random Forest': rf_model,
    'XGBoost': xgb_model
}

df = pd.read_csv('data/cleaned_ml_data.csv')
x = df.drop(columns=['is_churn'])
y = df['is_churn']

_, x_test, _, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


#ROC plot
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
plt.title('ROC Curve Comparison')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(alpha=0.3)

#Precision/Recall plot
plt.subplot(1, 2, 2)
metrics_data = []

for name, model in models.items():
    y_pred = model.predict(X_test)
    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average=None)
    metrics_data.append([name, p[1], r[1]])

metrics_df = pd.DataFrame(metrics_data, columns=['Model', 'Precision', 'Recall']).set_index('Model')
metrics_df.plot(kind='bar', ax=plt.gca(), color=['#3498db', '#e74c3c'])
plt.title('Precision vs Recall (Churn Class)')
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()


print("\n--- Summary Table ---")
print(metrics_df)