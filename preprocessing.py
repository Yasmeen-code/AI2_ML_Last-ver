# ===========================
#      preprocessing.py
# ===========================

import pandas as pd
import numpy as np

def load_and_clean_data():
    df = pd.read_csv('plant_health_data.csv')
    print("File Loaded Successfully")
    print("Shape:", df.shape)
    print(df.info())

    mapping = {'High Stress': 2, 'Moderate Stress': 1, 'Healthy': 0}
    df['Plant_Health_Status_Encoded'] = df['Plant_Health_Status'].map(mapping)
    
    df = df.drop(columns=['Plant_Health_Status', 'Plant_ID', 'Timestamp'])

    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    numeric_cols = numeric_cols.drop('Plant_Health_Status_Encoded')  

    print("\n=== Checking Outliers using IQR ===")

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
        print(f"{col}: Found {outliers.count()} outliers")

        df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
        df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])

    print("\nOutliers handled successfully using IQR winsorization.\n")

    return df