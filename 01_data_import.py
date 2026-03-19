import pandas as pd
import random

train_path = 'data/kkbox-churn-prediction-challenge/train_v2.csv'
members_path = 'data/kkbox-churn-prediction-challenge/members_v3.csv'
transactions_path = 'data/kkbox-churn-prediction-challenge/transactions_v2.csv'

#create sample in order to reduce big dataset to cleanup data easier
sample = 0.01
def skip_logic(index):
    if index == 0:
        return False
    return random.random() > sample

#target, customer and transactions information import
sample_df = pd.read_csv(train_path, skiprows=skip_logic)
members_df = pd.read_csv(members_path)

transactions_df = pd.read_csv(transactions_path)
transactions_df = transactions_df.sort_values('transaction_date')
transactions_df = transactions_df.drop_duplicates(subset=['msno'], keep='last')


final_df = (
    sample_df
    .merge(members_df, on='msno', how='left')
    .merge(transactions_df, on='msno', how='left')
)


final_df.to_csv('data/raw_merged_data.csv', index=False)


