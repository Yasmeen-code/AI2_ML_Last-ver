# ===========================
#           main.py
# ===========================

from preprocessing import load_and_clean_data
from data_analysis import (
    basic_summary, plot_target_distribution,
    univariate_histograms,
    correlation_heatmap, scatter_health_vs_features,analyze_soil_by_health,pair
)
from models import train_and_evaluate , split_and_scale


def main():
    df = load_and_clean_data()

    basic_summary(df)

    plot_target_distribution(df)

    numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    numeric_columns.remove('Plant_Health_Status_Encoded')

    pair(df)

    univariate_histograms(df, numeric_columns)
    environmental_conditions = ['Ambient_Temperature', 'Humidity', 'Light_Intensity']
    soil_properties = ['Soil_Moisture', 'Soil_Temperature', 'Soil_pH', 'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level']

    scatter_health_vs_features(df, features=soil_properties)
    scatter_health_vs_features(df, features=environmental_conditions)

    soil_properties = ['Soil_Moisture', 'Soil_Temperature', 'Soil_pH',
                       'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level']
    soil_mean, soil_std = analyze_soil_by_health(df, soil_properties)
    
    correlation_heatmap(df)

    X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale(df)

    train_and_evaluate(X_train_scaled, X_test_scaled, y_train, y_test, scaler)
    
if __name__ == "__main__":
    main()
