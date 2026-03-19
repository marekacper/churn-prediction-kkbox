import pandas as pd

df = pd.read_csv('data/raw_merged_data.csv')

#change of date columns to proper format
date_cols = ['registration_init_time', 'transaction_date', 'membership_expire_date']

for col in date_cols:
    df[col] = pd.to_datetime(
        df[col].astype(str).str[:8],
        format='%Y%m%d',
        errors='coerce'
    )

df['tenure_days'] = (df['membership_expire_date'] - df['registration_init_time']).dt.days

#handling NaN's
#gender - fill with 'unknown'
df['gender'] = df['gender'].fillna('unknown')

#age - fill with median
age_median = df['bd'].median()
df['bd'] = df['bd'].fillna(age_median)

#city and registration method filled with -1, so that model will take is as missing value
df['city'] = df['city'].fillna(-1)
df['registered_via'] = df['registered_via'].fillna(-1)

#tenure_days - fill with median
tenure_median = df['tenure_days'].median()
df['tenure_days'] = df['tenure_days'].fillna(tenure_median)

#drop rows with no transaction history
df = df.dropna(subset=['is_cancel'])

#refactoring categorical variable for three binary columns
final_df = pd.get_dummies(df, columns=['gender'], dtype=int)

#drop date columns and customer's id for modeling dataset
final_df = final_df.drop(columns=date_cols)
final_df = final_df.drop(columns=['msno'])

final_df.to_csv('data/cleaned_ml_data.csv', index=False)
print(final_df.info())