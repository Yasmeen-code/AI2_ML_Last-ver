# ===========================
#            eda.py
# ===========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def basic_summary(df):
    print(df.head())
    print(df.describe().T)
    print(df.info())
    print("Missing values:", df.isna().sum())
    print("Duplicates:", df.duplicated().sum())
    print("Unique values per column:\n", df.nunique())

def plot_target_distribution(df):
    if 'Plant_Health_Status_Encoded' in df.columns:
        column_name = 'Plant_Health_Status_Encoded'
    elif 'Plant_Health_Status' in df.columns:
        column_name = 'Plant_Health_Status'
    else:
        print(" No target column found in dataframe.")
        return
    vals = df[column_name].value_counts()
    vals.plot.pie(autopct='%1.1f%%', startangle=90,
                  explode=[0.05]*vals.nunique(),
                  colors=sns.color_palette('muted'))
    plt.title('Target Percentages')
    plt.ylabel('')
    plt.tight_layout()
    plt.show()

def univariate_histograms(df, numeric_columns):
    plt.figure(figsize=(16, 20))
    colors = sns.color_palette("muted", len(numeric_columns))

    for i, col in enumerate(numeric_columns):
        plt.subplot(4, 3, i + 1)
        sns.histplot(df[col], kde=True, bins=10, color=colors[i])
        plt.title(f'{col} Distribution')

    plt.tight_layout()
    plt.show()

def pair(df):
    sns.pairplot(df, hue='Plant_Health_Status_Encoded', palette='muted')
    plt.suptitle('Pairplot of Features Colored by Plant Health Status')
    plt.show()

def correlation_heatmap(df):
    numerical = df.select_dtypes(include=[np.number])
    corr = numerical.corr()

    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, cmap='YlGnBu', fmt='.2f')
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.show()

def scatter_health_vs_features(df, features, health_indicators=None, hue_col=None, figsize=(20,12), palette='muted', alpha=0.7):
    if health_indicators is None:
        health_indicators = ['Chlorophyll_Content', 'Electrochemical_Signal']

    if hue_col is None:
        if 'Plant_Health_Status' in df.columns:
            hue_col = 'Plant_Health_Status'
        elif 'Plant_Health_Status_Encoded' in df.columns:
            hue_col = 'Plant_Health_Status_Encoded'
        else:
            raise ValueError("No column found for Plant Health Status")

    plt.figure(figsize=figsize)
    plot_index = 1

    for health_indicator in health_indicators:
        for feature in features:
            plt.subplot(len(health_indicators), len(features), plot_index)
            sns.scatterplot(
                x=feature,
                y=health_indicator,
                hue=hue_col,
                data=df,
                palette=palette,
                alpha=alpha
            )
            plt.title(f'{health_indicator} vs {feature}')
            plt.xlabel(feature.replace('_', ' '))
            plt.ylabel(health_indicator.replace('_', ' '))
            plt.legend(title='Health Status', loc='upper right')
            plot_index += 1

    plt.tight_layout()
    plt.show()

def analyze_soil_by_health(df, soil_properties=None, display_tables=True):

    if soil_properties is None:
        soil_properties = [
            'Soil_Moisture', 'Soil_Temperature', 'Soil_pH',
            'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level'
        ]
    
    soil_mean = df.groupby('Plant_Health_Status_Encoded')[soil_properties].mean()
    soil_std = df.groupby('Plant_Health_Status_Encoded')[soil_properties].std()
    
    if display_tables:
        print("----- Mean Soil Properties by Plant Health Status -----")
        print(soil_mean)
        print("\n----- Standard Deviation of Soil Properties by Plant Health Status -----")
        print(soil_std)
    
    return soil_mean, soil_std