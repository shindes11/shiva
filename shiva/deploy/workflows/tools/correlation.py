import pandas as pd
import numpy as np
import json
from sklearn.feature_selection import mutual_info_regression
from datetime import datetime as dt
from typing import Dict, Any
def filterIQRoutliers_ex_target0(json_data, target_col):
    """
    Eliminates the outliers from all the numeirc features of the data after imputing the null values with the mean 
    of respective columns. The mean is calculated by temporarily dropping the null values and removing the outliers.
    This function is used in the dependency agent which evaluates the correlation, MI, and MIC of the features.
    
    Parameters:
    - json_data: A list of dictionaries containing the data.
    - target_col: The name of the feature (column) whose outliers need to be filtered along with the other covariate features.
    
    Returns:
    - A clean dataframe after removing the outliers and imputing the null values with the feature mean.
    """
    # Step 1: Convert JSON to DataFrame
    df = pd.DataFrame(json_data)
    # Step 2: Remove rows where target == 0 if they are more than 30%
    zero_target_ratio = (df[target_col] == 0).mean()
    if zero_target_ratio > 0.3:
        df = df[df[target_col] != 0]
    try:
        # Step 3: Identify columns for IQR outlier removal
        default_cols = ['date','timestamp','hour_of_the_day_x','day_of_the_week','week_of_the_month_x','month_of_the_year','tenantid',
                        'v2tenant','week_of_the_month_y', 'start_timestamp', 'datetime','hour', 'end_timestamp','hour_of_the_day_y']
        null_only_cols = df.columns[df.isnull().all()].tolist()
        outlier_cols = [
            col for col in df.columns
            if col not in default_cols and col not in null_only_cols and col != target_col and df[col].dtype in [np.float64, np.int64]
        ]
        
        for col in outlier_cols + [target_col]:
            # Step 1: Temporarily drop rows where this column is null
            temp_col_data = df[[col]].dropna()
            # Step 2: Compute IQR bounds for this column
            Q1 = temp_col_data[col].quantile(0.25)
            Q3 = temp_col_data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            # Step 3: Filter out outliers
            cleaned_col_data = temp_col_data[(temp_col_data[col] >= lower) & (temp_col_data[col] <= upper)]
            # Step 4: Compute mean of cleaned data
            clean_mean = cleaned_col_data[col].mean()
            # Step 5: Impute original column's nulls with cleaned mean
            df[col] = df[col].fillna(clean_mean)

        # Step 7: Final outlier removal on fully imputed df
        for col in outlier_cols + [target_col]:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            df = df[(df[col] >= lower) & (df[col] <= upper)]
    except Exception as e:
        print("Returning data as it as by skipping outlier treatment due to ", e)
    return df
def dependency_analysis_agent(json_data, target_col):
    
    """
    Finds the highly correlated and highly dependent features with the target feature using techniques like pearson correlation, 
    mutual information, and maximal information coefficient. The features which are common in top 5 highly dependent features using MI,
    top 5 highly dependent features using MIC, and highly correlated features having pearson correlation greater than abs(0.5) are 
    considered as the highly correlated and dependent features to the target feature. 
    
    Parameters:
    - json_data: A list of dictionaries containing the data.
    - target_col: The name of the feature (column) whose dependency analysis is executed with the other covariate features.
    
    Returns:
    - A json with the target column mentioned and the highly correlated and dependent features to the target.

    Prompt examples:
    - What are the highly dependent features to oee?
    - Find the correlation of cycletime with ooe
    - How is load_percent correlated to cycletime
    """
    final_result = []
    df = pd.DataFrame(json_data)
    for machine in df['machineid'].unique():
        machine_result = {}
        try:
            machine_data_df = df[df['machineid']==machine]
            machine_data = machine_data_df.to_dict(orient='records')
            cleaned_df = filterIQRoutliers_ex_target0(machine_data, target_col)
            default_cols = ['date','timestamp','hour_of_the_day_x','day_of_the_week','week_of_the_month_x','month_of_the_year','tenantid',
                        'v2tenant','week_of_the_month_y', 'start_timestamp', 'datetime','hour', 'end_timestamp','hour_of_the_day_y']
            null_only_cols = cleaned_df.columns[cleaned_df.isnull().all()].tolist()
            numeric_cols = [
                col for col in cleaned_df.columns
                if col not in default_cols and col not in null_only_cols and cleaned_df[col].dtype in [np.float64, np.int64]
            ]
            numeric_df = cleaned_df[numeric_cols]
            if target_col not in numeric_df.columns:
                return {
                    'machine id': machine,
                    'message': 'The target column is not available in the data set'
                }

            # Step 3: Separate features and target
            X = numeric_df.drop(columns=[target_col])
            y = numeric_df[target_col]
            if not X.empty:
                if len(numeric_df) >= 5:
                    # Step 4: Pearson correlation
                    corr_values = numeric_df.corr().loc[target_col].drop(labels=[target_col])
                    strong_corr = corr_values[(corr_values > 0.5) | (corr_values < -0.5)]
                    strong_corr = strong_corr.dropna().to_dict()
                    # Step 5: Mutual Information
                    mi_scores = mutual_info_regression(X, y, discrete_features='auto')
                    mi_dict = dict(zip(X.columns, mi_scores))
                    top_mi = dict(sorted(mi_dict.items(), key=lambda x: x[1], reverse=True)[:5])
                    
                    # Step 7: Identify common features
                    common_features = list(set(strong_corr.keys()) & set(top_mi.keys()))
                    machine_result = {
                    "machine id": machine,
                    "target": target_col,
                    "result": (
                        f"Highly correlated features with target {target_col} based on Pearson and MI: {', '.join(common_features)}"
                        if common_features
                        else f"There are no common features between Pearson correlation and Mutual Information that are highly correlated with the target '{target_col}'."
                    )
                    }
                else:
                    machine_result = {
                    'machine id': machine,
                    'message': f"Insufficient data (only {len(numeric_df)} samples) to compute mutual information. Minimum 5 required."
                }
            else:
                machine_result = {
                    'machine id': machine,
                    'message': 'There are no covariate columns along with the target column to do correlation analysis on.'
                }
        except Exception as e:
            machine_result = {
                'machine id': machine,
                'error': e
            }
        final_result.append(machine_result)
    return final_result
