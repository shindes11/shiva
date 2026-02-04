import json
import re
import pandas as pd
import numpy as np

#seasonality
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller
from scipy.stats import shapiro
from scipy.signal import find_peaks
from datetime import datetime as dt




def correlation(data, columns, param):
    """
    Calculate the correlation of a specified parameter with other columns 
    in a DataFrame and return significant correlations.
    The dataframe needs to have the columns for which the correlation is to be found out.
    The function does handel in case the dataframe doesnot have the correct column.
    This function computes the correlation of the specified `param` with other 
    columns in `corr_df` that are provided in the `columns` list. It filters out 
    columns not present in `corr_df` and returns a dictionary of columns with 
    a correlation value greater than or equal to 0.6 or less than -0.6.
    Args:
        data (list od dictionaries or json): SQL generated data.
        columns (list of str): List of columns to consider for correlation.
        param (str): The parameter (column name) for which correlations are calculated.
    Returns:
        dict: A dictionary where keys are column names and values are 
        correlation coefficients that are >= 0.6 or < -0.6.
    """
    def filterIQROutliers(df, list_param):
        """
            Remove outliers for the specified columns in the DataFrame.
            
            This function removes outliers from the DataFrame `df` for each column specified in `list_param`.
            'list_param' is used so that it can work with single or multiple parameters.
            It uses the IQR method to identify and remove outliers.
            
            Args:
                df (pd.DataFrame): The DataFrame containing the data.
                list_param (list of str): List of columns for which to remove outliers.
            
            Returns:
                pd.DataFrame: The DataFrame with outliers removed for the specified columns.
        """
        print('length of new df',len(df))
        for param in list_param:
            if param not in df.columns:
                print(f"Column {param} not found in the dataframe.")
                continue
            if df[param].dropna().empty:
                print(f"Column {param} in dataframe contains only NaN values.")
                continue
            Q1 = df[param].quantile(0.25)
            Q3 = df[param].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
    
            df = df[(df[param] >= lower_bound) & (df[param] <= upper_bound)]
        print('length of new df',len(df))
        return df
        
    corr_df = pd.DataFrame(data)
    if param not in columns:
        columns.append(param)
    # Filter out columns that are not in the dataframe
    columns = [col for col in columns if col in corr_df.columns]
    if not columns:
        raise ValueError("No valid columns provided.")
        
    # Outlier removal is necessary for correlation
    corr_df = filterIQROutliers(corr_df, columns)
    corr_df = corr_df[columns].corr()
    correlation_dict = dict(corr_df[param])
    significant_corr = {}
    for key, value in correlation_dict.items():
        if key != param:
           significant_corr[key] = value

    return significant_corr

# def analyze_seasonality(json_data, parameter, freq):
#     """
#     Analyzes seasonality in a time series.
#     Parameters:
#     - json_data: List of dictionaries with 'timestamp' and a key representing the parameter.
#     - parameter: Key in the dictionaries to analyze.
#     - freq: Data frequency (e.g., 'H' for hourly, 'D' for daily).  
#     Returns:
#     - Dictionary with trend, seasonal patterns, and interpretations.
#     """
#     timestamps = [dt.fromtimestamp(item['timestamp'] / 1000) for item in json_data]
#     values = [item.get(parameter) for item in json_data]
    
#     sorted_indices = sorted(range(len(timestamps)), key=lambda i: timestamps[i])
#     timestamps = [timestamps[i] for i in sorted_indices]
#     values = [values[i] for i in sorted_indices]
    
#     filled_values = []
#     last_value = None
#     for value in values:
#         if value is None:
#             filled_values.append(last_value)
#         else:
#             filled_values.append(value)
#             last_value = value

#     if None in filled_values:
#         raise ValueError("Data contains None values after forward-filling, which is not supported.")
    
#     acf_values = acf(filled_values, nlags=50)
    
#     peaks, _ = find_peaks(acf_values)
    
#     if len(peaks) > 1:
#         dominant_period = peaks[1]
#     else:
#         dominant_period = 24 * 7 

#     stl = STL(filled_values, period=dominant_period)
#     result = stl.fit()
    
#     trend = result.trend
#     seasonal = np.array(result.seasonal)
#     residual = np.array(result.resid)

#     residual_std = np.std(residual)
#     ljungbox_pvalue = adfuller(residual)[1]
#     shapiro_stat, shapiro_pvalue = shapiro(residual)
    
#     # Interpret trend
#     trend_slope = np.polyfit(range(len(trend)), trend, 1)[0]
#     trend_description = (
#         f"The overall trend shows {'an increasing' if trend_slope > 0 else 'a decreasing'} "
#         f"pattern over time with a slope of {trend_slope:.3f}."
#     )

#     # Interpret seasonal patterns
#     seasonal_peak_value = np.max(seasonal)
#     seasonal_trough_value = np.min(seasonal)
#     seasonal_peak_idx = np.argmax(seasonal)
#     seasonal_trough_idx = np.argmin(seasonal)
    
#     # Extract month names if timestamps are available
#     seasonal_peak_month = timestamps[seasonal_peak_idx].strftime('%B') if seasonal_peak_idx < len(timestamps) else 'Unknown'
#     seasonal_trough_month = timestamps[seasonal_trough_idx].strftime('%B') if seasonal_trough_idx < len(timestamps) else 'Unknown'

#     # Ensure no None values in the values list
#     min_value = min(filled_values) if filled_values else 0
#     seasonal_pattern_description = (
#         f"The data exhibits clear {'additive' if min_value > 0 else 'multiplicative'} "
#         f"seasonal patterns with peaks around {seasonal_peak_month} and troughs around {seasonal_trough_month}."
#     )
    
#     # Analyze residuals and model fit
#     if ljungbox_pvalue < 0.05:
#         residual_description = (
#             f"The residuals have a standard deviation of {residual_std:.2f}. "
#             f"The Ljung-Box test p-value is {ljungbox_pvalue:.3f}. Since this p-value is below 0.05, it indicates that there is significant autocorrelation in the residuals. This suggests that the model may not have captured all the patterns in the data, and further refinement may be needed."
#             f" The Shapiro-Wilk test p-value is {shapiro_pvalue:.3f}. A p-value above 0.05 indicates that the residuals are approximately normally distributed, which is a positive sign for model assumptions."
#         )
#     else:
#         residual_description = (
#             f"The residuals have a standard deviation of {residual_std:.2f}. "
#             f"The Ljung-Box test p-value is {ljungbox_pvalue:.3f}. Since this p-value is above 0.05, it suggests that there is no significant autocorrelation in the residuals, which indicates that the model has captured the underlying patterns well."
#             f" The Shapiro-Wilk test p-value is {shapiro_pvalue:.3f}. A p-value above 0.05 indicates that the residuals are approximately normally distributed, which is a positive sign for model assumptions."
#         )
    
#     fitting_quality = (
#         "The model fitting is considered {'not fully satisfactory' if ljungbox_pvalue < 0.05 else 'satisfactory'}. "
#         "Although the residuals are approximately normally distributed, "
#         f"{'the significant autocorrelation detected by the Ljung-Box test suggests that the model has not fully captured the underlying patterns in the data.' if ljungbox_pvalue < 0.05 else 'the absence of significant autocorrelation suggests that the model has captured the underlying patterns well.'}"
#     )

#     if freq == 'H':
#         hours = [t.hour for t in timestamps]
#         hourly_avg = np.array([np.mean([v for i, v in enumerate(filled_values) if hours[i] == h]) for h in range(24)])
#         hourly_peaks = np.argmax(hourly_avg)
#         hourly_troughs = np.argmin(hourly_avg)
        
#         hourly_description = (
#             f"Hourly analysis shows that the parameter value rises around {hourly_peaks}:00 and "
#             f"falls around {hourly_troughs}:00."
#         )
#     else:
#         hourly_description = "Hourly analysis is not applicable for the selected frequency or index type."

#     return {
#         'trend_description': trend_description,
#         'seasonal_pattern_description': seasonal_pattern_description,
#         #'residual_description': residual_description,
#         #'fitting_quality': fitting_quality,
#         'hourly_patterns': hourly_description,
#         'dominant_period': dominant_period
#     }
from datetime import datetime as dt
import numpy as np
from statsmodels.tsa.stattools import acf, adfuller
from scipy.signal import find_peaks
from scipy.stats import shapiro
from statsmodels.tsa.seasonal import STL

def analyze_seasonality(json_data, parameter, freq ='H', analysis_type="all"):
    timestamps = [dt.fromtimestamp(item['timestamp'] / 1000) for item in json_data]
    values = [item.get(parameter) for item in json_data]
    
    sorted_indices = sorted(range(len(timestamps)), key=lambda i: timestamps[i])
    timestamps = [timestamps[i] for i in sorted_indices]
    values = [values[i] for i in sorted_indices]
    
    filled_values = []
    last_value = None
    for value in values:
        if value is None:
            filled_values.append(last_value)
        else:
            filled_values.append(value)
            last_value = value

    if None in filled_values:
        raise ValueError("Data contains None values after forward-filling, which is not supported.")
    
    acf_values = acf(filled_values, nlags=50)
    peaks, _ = find_peaks(acf_values)
    dominant_period = peaks[1] if len(peaks) > 1 else 24 * 7  
    
    stl = STL(filled_values, period=dominant_period)
    result = stl.fit()
    
    trend = result.trend
    seasonal = np.array(result.seasonal)
    residual = np.array(result.resid)
    
    trend_slope = np.polyfit(range(len(trend)), trend, 1)[0]
    trend_description = (
        f"The overall trend shows {'an increasing' if trend_slope > 0 else 'a decreasing'} "
        f"pattern over time with a slope of {trend_slope:.3f}."
    )
    
    seasonal_peak_idx = np.argmax(seasonal)
    seasonal_trough_idx = np.argmin(seasonal)
    seasonal_peak_month = timestamps[seasonal_peak_idx].strftime('%B') if seasonal_peak_idx < len(timestamps) else 'Unknown'
    seasonal_trough_month = timestamps[seasonal_trough_idx].strftime('%B') if seasonal_trough_idx < len(timestamps) else 'Unknown'
    min_value = min(filled_values) if filled_values else 0
    seasonal_pattern_description = (
        f"The data exhibits clear {'additive' if min_value > 0 else 'multiplicative'} "
        f"seasonal patterns with peaks around {seasonal_peak_month} and troughs around {seasonal_trough_month}."
    )
    
    if freq == 'H':
        hours = [t.hour for t in timestamps]
        hourly_avg = np.array([np.mean([v for i, v in enumerate(filled_values) if hours[i] == h]) for h in range(24)])
        hourly_peaks = np.argmax(hourly_avg)
        hourly_troughs = np.argmin(hourly_avg)
        hourly_description = (
            f"Hourly analysis shows that the parameter value rises around {hourly_peaks}:00 and "
            f"falls around {hourly_troughs}:00."
        )
    else:
        hourly_description = "Hourly analysis is not applicable for the selected frequency."
    
    result_dict = {}
    
    if analysis_type == "trend" or analysis_type == "all":
        result_dict["trend_description"] = trend_description
    
    if analysis_type == "seasonality" or analysis_type == "all":
        result_dict["seasonal_pattern_description"] = seasonal_pattern_description
    
    if analysis_type == "all":
        result_dict["hourly_patterns"] = hourly_description
        result_dict["dominant_period"] = dominant_period
    return result_dict



def getDowntimeCategorizationPareto(json_data):
    """
    The getDowntimeCategorizationPareto function processes downtime data provided in JSON format to identify significant categories contributing to total breakdown time.

    Input:
    json_data: A non-empty list of dictionaries containing at least two keys:
    downtime_subtype: The specific type of downtime.
    breakdown_time: The duration of each downtime incident.
    
    Output:
    A dictionary where keys are integers representing the rank of the subtype, and values are another dictionary containing the subtype name and its percentage contribution. If no significant contributors are found, a message indicating this is returned.
    """

    try:
        if not isinstance(json_data, list) or not json_data:
            raise ValueError("The input json_data must be a non-empty list or a valid JSON string.")

        df = pd.DataFrame(json_data)

        if df.empty:
            raise ValueError("The DataFrame created from the JSON data is empty.")

        required_columns = ['downtime_subtype', 'breakdown_time']
        missing_columns = [col for col in required_columns if col not in df.columns]

        if missing_columns:
            raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

        breakdown_time = df.groupby('downtime_subtype')['breakdown_time'].sum()
        total_downtime = breakdown_time.sum()

        if total_downtime == 0:
            raise ValueError("The total breakdown time is zero, unable to calculate percentages.")

        breakdown_time = breakdown_time.sort_values(ascending=False)
        category_percentages = breakdown_time / total_downtime * 100

        filtered_values = category_percentages[category_percentages.cumsum() <= 80]

        vital_few_dict = {i: {subtype: percentage} for i, (subtype, percentage) in enumerate(filtered_values.items(), start=1)}

        if not vital_few_dict:
            major_contributors = category_percentages[(category_percentages.cumsum() > 80) & 
                                                      (category_percentages.cumsum() <= 100)]

            if not major_contributors.empty:
                top_major_contributor = major_contributors.head(1)
                subtype, percentage = top_major_contributor.index[0], top_major_contributor.values[0]
                return {1: {subtype: percentage}}

            return {"message": "There are no major contributors!"}

        return vital_few_dict

    except ValueError as e:
        raise ValueError(f"Value error: {str(e)}")
    except KeyError as e:
        raise KeyError(f"Key error: The expected key '{e}' is missing in the input JSON data.")
    except Exception as e:
        raise Exception(f"An unexpected error occurred: {str(e)}")

#Function for Decode JWT token
import jwt 
def decodeJwt(token):
    try:
        # Attempt to decode the JWT without verifying the signature
        decoded = jwt.decode(token, options={"verify_signature": False})
        
        # Extract the claims
        claims = decoded.get("https://hasura.io/jwt/claims", {})
        user_id = claims.get("x-hasura-user-id")
        tenantid = claims.get("x-hasura-tenant-id")
        role = claims.get("x-hasura-default-role")
        return {
            "user_id": user_id,
            "V2tenant": tenantid,
            "role": role
        }
    except jwt.ExpiredSignatureError:
        print("Error: The token has expired.")
        return None
    except jwt.InvalidTokenError:
        print("Error: Invalid token.")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None

# Colour classification  
def colorClassification(feature_value, max_value, optimization_direction):
    """
    Classifies a feature's value into 'Green', 'Amber', or 'Red' based on thresholds. 
    Args:
        feature_value (float): The value to classify.
        max_value (float): Maximum value for the feature. For percentages, use 100. 
                           For time-based features, use predefined max values:
                           - hour: 3,600,000 ms
                           - day: 86,400,000 ms
                           - week: 604,800,000 ms
                           - month: ~2,592,000,000 ms
                           - year: 31,536,000,000 ms
                           - shift: 83,600,000 ms
        optimization_direction (str): 'maximize' or 'minimize'.
    Returns:
        str: 'Green', 'Amber', or 'Red' based on classification.
    """
    if optimization_direction=='maximize':
        green_threshold = (0.7 * max_value, max_value)
        amber_threshold = (0.3 * max_value, 0.7 * max_value)
        red_threshold = (0, 0.3 * max_value)
    elif optimization_direction=='minimize':
        green_threshold = (0, max_value * 0.3)
        amber_threshold = (max_value * 0.3, max_value * 0.7)
        red_threshold = (max_value * 0.7, max_value)
    if green_threshold[0] <= feature_value <= green_threshold[1]:
        return 'Green'
    elif amber_threshold[0] <= feature_value <= amber_threshold[1]:
        return 'Amber'
    elif red_threshold[0] <= feature_value <= red_threshold[1]:
        return 'Red'

    return 'Red'

# Function for detect Anomalies

def detectAnomalies(json_data, feature_name):
    """
    Detects anomalies in the data based on the 2 standard deviation rule.
    
    Parameters:
    - json_data: A list of dictionaries containing the data.
    - feature_name: The name of the feature (column) to check for anomalies.
    
    Returns:
    - A list of dictionaries containing the anomalous data points for the specified feature.
    """
    try:
        df = pd.DataFrame(json_data)
        
        if feature_name not in df.columns:
            raise ValueError(f"Feature '{feature_name}' not found in the input data.")
        
        feature_mean = df[feature_name].mean()
        feature_std = df[feature_name].std()
        
        lower_bound = feature_mean - 2 * feature_std
        upper_bound = feature_mean + 2 * feature_std
        
        df['stddev_anomaly'] = df[feature_name].apply(lambda x: 1 if x < lower_bound or x > upper_bound else 0)
        
        anomalies = df[df['stddev_anomaly'] == 1][[feature_name]]
        
        return anomalies.to_dict(orient='records')
    
    except Exception as e:
        return {"error": str(e)}

# Function for all feactures pareto analysis 

def getTimePareto(json_data, category_column, feature_name):
    """
    The getTimePareto function analyzes time loss data provided in JSON format to identify the major contributors based on the Pareto principle.

    Input:
    json_data: A non-empty list of dictionaries where each dictionary contains at least two keys:
    feature_name: The value representing time loss for a specific event.
    category_column: A categorical identifier (e.g., machine ID, downtime type) for grouping the data.
    
    Output:
    A list of dictionaries containing:
    category_column: The name of the category.
    Time_Loss: The total time loss for that category.
    Percent_contribution: The percentage contribution of that category to the total time loss.
    If there are no contributors, a message indicating this is returned.
    """
    try:
        if not isinstance(json_data, list) or not json_data:
            raise ValueError("The input json_data must be a non-empty list.")
        if not isinstance(category_column, str) or not category_column:
            raise ValueError("The category_column must be a non-empty string.")
        df = pd.DataFrame(json_data)
        if df.empty:
            raise ValueError("The DataFrame created from the JSON data is empty.")
        required_columns = [feature_name, category_column]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
        df['Time_Loss'] = df[feature_name]
        df = df[df['Time_Loss'] >= 0]
        pareto_df = df.groupby(category_column)['Time_Loss'].sum().reset_index()
        if pareto_df.empty:
            raise ValueError("The grouping operation resulted in an empty DataFrame.")
        pareto_df = pareto_df.sort_values(by='Time_Loss', ascending=False)
        total_loss = pareto_df['Time_Loss'].sum()
        if total_loss == 0:
            raise ValueError("The total Time_Loss is zero, unable to calculate percentages.")
        pareto_df['Percent_contribution'] = pareto_df['Time_Loss'] / total_loss * 100
        pareto_df['Cumulative_Percentage'] = pareto_df['Percent_contribution'].cumsum()
        vital_few_df = pareto_df[pareto_df['Cumulative_Percentage'] <= 80]
        if vital_few_df.empty:
            major_contributors = pareto_df[(pareto_df['Cumulative_Percentage'] > 80) & 
                                            (pareto_df['Cumulative_Percentage'] <= 100)]
            print(major_contributors)
            if not major_contributors.empty:
                return major_contributors.head(1)[[category_column, 'Time_Loss', 'Percent_contribution']].to_dict(orient='records')
            return {"message": "There are no major contributors!"}
        return vital_few_df[[category_column, 'Time_Loss', 'Percent_contribution']].to_dict(orient='records')
    except KeyError as e:
        raise KeyError(f"Key error: The expected key '{e}' is missing in the input JSON data.")
    except ValueError as e:
        raise ValueError(f"Value error: {str(e)}")
    except Exception as e:
        raise Exception(f"An unexpected error occurred: {str(e)}")


import json
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema

def analyzeGraph(json_data):
    # Load JSON data
    data = json_data
    # Identify parameter name dynamically (excluding timestamp)
    parameter_name = [key for key in data[0] if key != "timestamp"][0]
    
    timestamps = [entry["timestamp"] for entry in data]
    values = [entry[parameter_name] for entry in data]
    
    # Convert to DataFrame for analysis
    df = pd.DataFrame({"timestamp": pd.to_datetime(timestamps, unit='ms'), "value": values})
    df = df.groupby("timestamp").sum().reset_index()  # Summing values for duplicate timestamps
    df = df.sort_values("timestamp")
    
    # Identify peaks and lows
    peak_indices = argrelextrema(df["value"].values, np.greater)[0]
    low_indices = argrelextrema(df["value"].values, np.less)[0]
    
    peaks = df.iloc[peak_indices]
    lows = df.iloc[low_indices]
    
    # Construct explanation
    explanation = f"Analyzing parameter: {parameter_name}\n"
    explanation += f"Total data points: {len(df)}\n"
    
    if not peaks.empty:
        explanation += f"Highest Peak: {peaks['value'].max()} at {peaks.loc[peaks['value'].idxmax(), 'timestamp']}\n"
    else:
        explanation += "No peaks detected.\n"
    
    if not lows.empty:
        explanation += f"Lowest Point: {lows['value'].min()} at {lows.loc[lows['value'].idxmin(), 'timestamp']}\n"
    else:
        explanation += "No lows detected.\n"
    
    explanation += "\nDetailed Trends:\n"
    for _, row in peaks.iterrows():
        explanation += f"Peak at {row['timestamp']} with value {row['value']}\n"
    for _, row in lows.iterrows():
        explanation += f"Low at {row['timestamp']} with value {row['value']}\n"
    return explanation

#________________________________________________________
# Final graph generator function for chart_type line, bar, pie, scatter
import pandas as pd
import random
from pandas.api.types import infer_dtype

def get_chartjs_config_auto(json_result, chart_type="line"):
    if isinstance(json_result, str):
        data = json.loads(json_result)
    else:
        data = json_result
    df = pd.DataFrame(data)
    # Convert data types based on inference
    for col in df.columns:
        series = df[col]
        inferred = infer_dtype(series, skipna=True)

        if inferred in ["string", "unicode"]:
            df[col] = series.astype(str)
        elif inferred == "boolean":
            df[col] = series.astype(bool)
        elif inferred == "integer":
            max_len = series.dropna().astype(str).str.len().max()
            if max_len and max_len >= 13:
                try:
                    df[col] = pd.to_datetime(series, unit="ms")
                    continue
                except Exception:
                    pass
            df[col] = pd.to_numeric(series, errors="coerce").astype("Int64")
        elif inferred == "floating":
            df[col] = pd.to_numeric(series, errors="coerce")
        else:
            try:
                df[col] = pd.to_datetime(series)
            except Exception:
                df[col] = series.astype(str)

    non_numeric = df.select_dtypes(exclude='number')
    numeric = df.select_dtypes(include='number')
    datetime_cols = df.select_dtypes(include='datetime64')

    def random_color():
        return f"rgba({random.randint(50,200)}, {random.randint(50,200)}, {random.randint(50,200)}, 0.7)"

    datasets = []
    labels = []

    # PIE CHART
    if chart_type == "pie":
        if len(numeric.columns) != 1:
            raise ValueError("Pie chart supports only one numeric column.")
        y_col = numeric.columns[0]
        x_col = non_numeric.columns[0] if not non_numeric.empty else "Category"
        labels = df[x_col].astype(str).tolist()
        values = df[y_col].fillna(0).tolist()
        background_colors = [random_color() for _ in values]
        datasets = [{
            "label": y_col,
            "data": values,
            "backgroundColor": background_colors
        }]
        
    # === SCATTER CHART ===
    elif chart_type == "scatter":
        if numeric.shape[1] < 2:
            raise ValueError("Scatter chart requires at least two numeric columns.")
        x_col, y_col = numeric.columns[:2]
        data_points = [{"x": x, "y": y} for x, y in zip(df[x_col], df[y_col])]
        return {
            "type": "scatter",
            "data": {
                "datasets": [{
                    "label": f"{y_col} vs {x_col}",
                    "data": data_points,
                    "backgroundColor": random_color()
                }]
            },
            "options": {
                "responsive": True,
                "scales": {
                    "x": {"type": "linear", "title": {"display": True, "text": x_col}},
                    "y": {"title": {"display": True, "text": y_col}}
                },
                "plugins": {
                    "title": {
                        "display": True,
                        "text": f"Scatter Plot of {y_col} vs {x_col}"
                    }
                }
            }
        }

    
    # LINE CHART
    elif chart_type == "line" and not datetime_cols.empty:
        x_col = datetime_cols.columns[0]
        df = df.sort_values(x_col)
        y_cols = numeric.columns.tolist()
        group_col = None

        for col in non_numeric.columns:
            if col != x_col:
                group_col = col
                break

        if group_col:
            for y_col in y_cols:
                grouped = df[[x_col, group_col, y_col]].dropna()
                for group_name, group_df in grouped.groupby(group_col):
                    group_df = group_df.sort_values(x_col)
                    datasets.append({
                        "label": f"{y_col} - {group_name}",
                        "data": group_df[y_col].tolist(),
                        "borderColor": random_color(),
                        "backgroundColor": random_color(),
                        "fill": False
                    })
            labels = [str(val) for val in sorted(df[x_col].dropna().unique())]
        else:
            labels = df[x_col].astype(str).tolist()
            for y_col in y_cols:
                datasets.append({
                    "label": y_col,
                    "data": df[y_col].fillna(0).tolist(),
                    "borderColor": random_color(),
                    "backgroundColor": random_color(),
                    "fill": True
                })

    # BAR CHART (auto decide between simple and stacked)
    elif chart_type == "bar":
        y_col = numeric.columns[0] if not numeric.empty else None
        x_col = None
        group_col = None

        if not datetime_cols.empty:
            x_col = datetime_cols.columns[0]
        elif not non_numeric.empty:
            x_col = non_numeric.columns[0]

        # Check for second non-numeric column to enable stacked bar
        for col in non_numeric.columns:
            if col != x_col:
                group_col = col
                break

        if group_col and y_col:
            # STACKED BAR
            grouped = df[[x_col, group_col, y_col]].dropna()
            pivot = grouped.pivot_table(index=x_col, columns=group_col, values=y_col, aggfunc='sum').fillna(0)
            labels = [str(l) for l in pivot.index]

            for group_name in pivot.columns:
                datasets.append({
                    "label": str(group_name),
                    "data": pivot[group_name].tolist(),
                    "backgroundColor": random_color(),
                    "stack": "stack1"
                })

            stacked = True

        else:
            # SIMPLE BAR
            y_cols = numeric.columns.tolist()
            if not x_col:
                raise ValueError("No x-axis (non-numeric or datetime) column available for bar chart.")
            labels = df[x_col].astype(str).tolist()
            for col in y_cols:
                datasets.append({
                    "label": col,
                    "data": df[col].fillna(0).tolist(),
                    "backgroundColor": random_color(),
                })
            stacked = False

    else:
        raise ValueError(f"Unsupported chart type: {chart_type}")
    # Final Chart.js Config
    config = {
        "type": "bar" if chart_type == "bar" else chart_type,
        "data": {
            "labels": labels,
            "datasets": datasets
        },
        "options": {
            "responsive": True,
            "plugins": {
                "title": {
                    "display": True,
                    "text": f"{chart_type.capitalize()} Chart"
                }
            }
        }
    }

    # Axis Config for non-pie charts
    if chart_type != "pie":
        config["options"]["scales"] = {
            "x": {
                "stacked": stacked if chart_type == "bar" else False,
                "title": {"display": True, "text": x_col if 'x_col' in locals() else ""}
            },
            "y": {
                "stacked": stacked if chart_type == "bar" else False,
                "title": {"display": True, "text": " / ".join(numeric.columns.tolist())}
            }
        }

    return config

#----------------------------------------------
import pandas as pd
import numpy as np
import re

# Function to extract toolpath from G-code blocktext
def extract_toolpath_from_blocktexts(lines):
    current_pos = {'X': 0.0, 'Y': 0.0, 'Z': 0.0}
    points = []

    for line in lines:
        line = line.strip().upper()
        if line.startswith(('G0', 'G1')):
            for axis in ['X', 'Y', 'Z']:
                match = re.search(f"{axis}(-?\\d+\\.?\\d*)", line)
                if match:
                    current_pos[axis] = float(match.group(1))
            points.append([current_pos['X'], current_pos['Y'], current_pos['Z']])
    return np.array(points)

# Nearest Neighbor Reordering (naive optimizer)
def nearest_neighbor_reorder(points):
    unvisited = list(points)
    path = [unvisited.pop(0)]
    while unvisited:
        last = path[-1]
        next_index = np.argmin([np.linalg.norm(p - last) for p in unvisited])
        path.append(unvisited.pop(next_index))
    return np.array(path)

# Function to calculate total travel distance between points
def calculate_total_distance(points):
    diffs = np.diff(points, axis=0)
    segment_lengths = np.linalg.norm(diffs, axis=1)
    return np.sum(segment_lengths)

# Function to update G-code with optimized toolpath
def update_gcode_with_optimized_toolpath(original_gcode_lines, optimized_toolpath):
    updated_lines = []
    point_idx = 0

    for line in original_gcode_lines:
        if line.strip().startswith(('G0', 'G1')) and any(c in line for c in 'XYZABCUVW'):
            if point_idx >= len(optimized_toolpath):
                break  # Stop if there are more motion lines than optimized points

            coords = optimized_toolpath[point_idx]
            point_idx += 1

            # Format the new G-code line with X, Y, Z
            new_line = f"G1 X{coords[0]:.3f} Y{coords[1]:.3f} Z{coords[2]:.3f}"
            updated_lines.append(new_line)
        else:
            updated_lines.append(line)

    return updated_lines

# MAIN function: Takes G-code as list of strings (lines)
def process_raw_gcode_lines(raw_gcode):

    # Split raw string into list of lines
    gcode_lines = raw_gcode.strip().split('\n')
    # Extract toolpath from G-code
    toolpaths = extract_toolpath_from_blocktexts(gcode_lines)

    # Optimize toolpath
    optimized_toolpath = nearest_neighbor_reorder(toolpaths)

    # Distance calculations
    original_distance = calculate_total_distance(toolpaths)
    optimized_distance = calculate_total_distance(optimized_toolpath)
    distance_reduction = original_distance - optimized_distance

    # print(f"Original Toolpath Distance: {original_distance:.2f} mm")
    # print(f"Optimized Toolpath Distance: {optimized_distance:.2f} mm")
    # print(f"Distance Reduced: {distance_reduction:.2f} mm\n")

    # Update G-code lines with optimized path
    updated_gcode = update_gcode_with_optimized_toolpath(gcode_lines, optimized_toolpath)

   
    return {
        "updated_gcode": updated_gcode,
        "original_distance": f"{original_distance:.2f} mm",
        "optimized_distance": f"{optimized_distance:.2f} mm",
        "distance_reduction": f"{distance_reduction:.2f} mm"
    }
