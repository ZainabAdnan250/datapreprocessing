from scipy import stats
import pandas as pd
sklearn preprocessing import StandardScaler
df = pd.read_csv('AI_Impact_on_jobs_2030.csv')
print(df.head())
df_cleaned = df.drop_duplicates()
print(df_cleaned.head())
print(df_cleaned.isnull().sum())
scaler = StandardScaler()
df_cleaned['Age'] = scaler.fit_transform(df_cleaned['Age'].values.reshape(-1,1))