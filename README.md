# Churn Prediction Analysis - KKBox Dataset

## Project Objective
The goal of this project is to build a predictive model identifying customers at risk of churning from a music streaming service. The analysis focuses on evaluating multiple machine learning architectures to identify behavioral drivers of cancellation and provide actionable insights for retention strategies.

## Data Pipeline and Engineering
The solution processes raw data from multiple sources including user demographics and historical transaction logs. To address the massive scale of the original dataset and optimize computational efficiency, a random sampling strategy was applied, utilizing 1% (0.01) of the total record volume. This ensured a representative distribution while maintaining a manageable memory footprint for local development.

Feature engineering involved calculating user tenure (tenure_days) from registration and expiration dates. Data cleaning was performed using median imputation for missing numerical values and an 'Unknown' category for missing demographic data. To prepare the dataset for non-linear algorithms, One-Hot Encoding was applied to categorical variables such as gender, city, and registration methods. Entries with no transaction history were removed to maintain data integrity.

## Model Architecture and Benchmarking
The project follows a model benchmarking approach, comparing a Random Forest baseline against an optimized XGBoost classifier. Both models were trained on an 80/20 train-test split and serialized using Joblib for consistent evaluation across different scripts. Random Forest served as a robust baseline for feature importance ranking, while XGBoost was implemented to capture complex non-linear relationships through gradient boosting.

## Performance Metrics Comparison
The comparison reveals that XGBoost significantly outperforms the Random Forest baseline in discriminative power. While Random Forest achieved a solid ROC AUC of 0.881, the XGBoost model reached 0.927, indicating a superior ability to distinguish between churn and non-churn events.

| Metric | Random Forest | XGBoost |
| :--- | :--- | :--- |
| **ROC AUC** | 0.881 | **0.927** |
| **Precision (Churn)** | 0.80 | **0.91** |
| **Recall (Churn)** | **0.57** | 0.54 |
| **Accuracy** | 0.96 | 0.96 |

### Model Evaluation Curves
![Model Comparison](plots/model_comparision.png)

## Feature Importance and Analysis
The model ranking reveals that behavioral and transactional data are significantly more predictive than demographic attributes. User tenure (tenure_days) emerged as the strongest indicator of loyalty, suggesting that new users represent the highest churn risk. Historical transaction data, specifically previous cancellation attempts (is_cancel), are highly correlated with final churn. 

Financial factors such as plan pricing and actual amount paid show higher importance than user age or location. Demographic features like gender and city showed negligible impact on the model decision-making process, confirming that usage patterns are better predictors of customer behavior than personal background.

![Feature Importance](plots/feature_importance.png)

## Conclusions
The analysis suggests that retention efforts should be prioritized based on user lifecycle stages rather than demographic segments. The high precision of 0.91 achieved by the XGBoost model allows for automated retention triggers with minimal budget waste on loyal customers. This project demonstrates that moving from a standard bagging approach (Random Forest) to boosting (XGBoost) significantly improves the model's reliability for business deployment.