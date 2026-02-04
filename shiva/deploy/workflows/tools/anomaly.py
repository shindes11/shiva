import pandas as pd
import numpy as np
import json
from datetime import datetime as dt


def anomaly_outlier_analysis_agent(json_data, target_col):
    print(json_data)
    print("Analyzing data for Anomalies...")
    
    """
    Identifies outliers in time series data and analyzes their characteristics.
    - Filters out rows with excessive zero values in the target column.
    - Detects extreme high and low values using the IQR method.
    - Summarizes the range and count of outliers, and inspects associated covariate ranges.

    Parameters:
    - json_data: A list of dictionaries containing the data.
    - target_col: The name of the feature (column) to analyze for outliers.

    Returns:
    - A dictionary containing:
    - Count of upper and lower outliers,
    - Ranges of extreme values in the target column,
    - Covariate value ranges corresponding to these outliers.

    Prompt examples:
    - What are the extreme anomalies in the downtime column?
    - List outliers in cycletime and related attribute ranges.
    - Are there high spikes in oee and what features were associated?
    """

    # Step 1: Convert JSON to DataFrame
    df = pd.DataFrame(json_data)

    
    final_result = []
    for machine in df['machineid'].unique():
        machine_result={}
        machine_data_df = df[df['machineid']==machine]
        # Step 2: Remove rows where target == 0 if they are more than 30%
        zero_target_ratio = (machine_data_df[target_col] == 0).mean()
        if zero_target_ratio > 0.3:
            machine_data_df = machine_data_df[machine_data_df[target_col] != 0]

        # Step 3: Identify columns for IQR outlier removal
        default_cols = ['date','timestamp','hour_of_the_day_x','day_of_the_week','week_of_the_month_x','month_of_the_year','tenantid',
                        'v2tenant','week_of_the_month_y', 'start_timestamp', 'datetime','hour', 'end_timestamp','hour_of_the_day_y']
        null_only_cols = machine_data_df.columns[machine_data_df.isnull().all()].tolist()
        outlier_cols = [
            col for col in machine_data_df.columns
            if col not in default_cols and col not in null_only_cols and col != target_col and machine_data_df[col].dtype in [np.float64, np.int64]
        ]
        
        # Temporarily exclude nulls for IQR outlier removal and mean calculation
        machine_data_df = machine_data_df.loc[machine_data_df[target_col].notna()]  # Filter rows with non-null values
        # Step 4: Remove outliers from data (non-null rows)
        Q1 = machine_data_df[target_col].quantile(0.25)
        Q3 = machine_data_df[target_col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 2 * IQR
        upper = Q3 + 2 * IQR
        # Create outlier flag column for the current column
        outlier_flag_col = f"{target_col}_outlier_flag"
        machine_data_df.loc[:, outlier_flag_col] = None 
        machine_data_df.loc[machine_data_df[target_col] < lower, outlier_flag_col] = 'lower'
        machine_data_df.loc[machine_data_df[target_col] > upper, outlier_flag_col] = 'upper'
        # Store extreme outlier rows
        extreme_values = machine_data_df[(machine_data_df[target_col] < lower) | (machine_data_df[target_col] > upper)]

        # Count how many in each category
        extreme_counts = extreme_values[outlier_flag_col].value_counts().to_dict()
        # Calculate min and max for each category
        extreme_ranges_target = extreme_values.groupby(outlier_flag_col)[target_col].agg(['min', 'max'])
        # calculate min and max for covariates
        cols_to_agg = [col for col in extreme_values.columns if col not in [target_col, outlier_flag_col]]
        # Apply aggregation on those columns
        extreme_ranges_covariates = extreme_values.groupby(outlier_flag_col)[cols_to_agg].agg(['min', 'max'])
        covariate_result = {}
        for _, row in extreme_ranges_covariates.iterrows():
            flag = row['flag'].values[0]
            covariate_result[flag] = {}
            for col in extreme_ranges_covariates.columns.levels[0]:
                if col == 'flag':
                    continue
                min_val = row[(col, 'min')]
                max_val = row[(col, 'max')]
                covariate_result[flag][col] = f"{min_val} - {max_val}"
        # Format output
        machine_result = {
            'machine id': machine,
            'counts of extremes': extreme_counts,
            'range of extremes': f"The extreme low values of the target column {target_col} range from {extreme_ranges_target[(extreme_ranges_target[outlier_flag_col]=='lower')]['min'].values[0]} to {extreme_ranges_target[(extreme_ranges_target[outlier_flag_col]=='lower')]['max'].values[0]} whereas the extreme high values of the target column {target_col} range from {extreme_ranges_target[(extreme_ranges_target[outlier_flag_col]=='upper')]['min'].values[0]} to {extreme_ranges_target[(extreme_ranges_target['outlier_flag_col']=='upper')]['max'].values[0]}",
            'range of corresponding covariates': covariate_result
        }
        final_result.append(machine_result)
    return final_result