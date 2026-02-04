import pandas as pd
import numpy as np
import json
from sklearn.feature_selection import mutual_info_regression
from datetime import datetime as dt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf
from scipy.signal import find_peaks
from scipy.stats import linregress
from statsmodels.tsa.stattools import adfuller, kpss
from typing import Dict, Any
from statsmodels.tsa.stattools import acf, pacf
def analyze_seasonality(json_data, target, freq):
    """
    Analyzes time series data to detect trend, seasonality, and recurring patterns.
    - Aggregates data to daily or hourly frequency.
    - Uses ACF and STL decomposition to identify dominant seasonality and trend direction.
    - Describes recurring hourly/daily patterns and classifies seasonality as additive or multiplicative.
    
    Parameters:
    - json_data: A list of dictionaries containing the data.
    - target_col: The name of the feature (column) whose trend and seasonality patterns needs to be analysed.
    
    Returns:
    - A dictionary with natural language descriptions of trend, seasonality, and pattern.

    Prompt examples:
    - Summarize the daily trend and seasonality in cycletime.
    - Is there a weekly seasonal pattern in the oee attribute?
    - Where are the peaks and troughs for last month's downtime data.
    """
    print("Analyzing seasonality...")
    
    df = pd.DataFrame(json_data)
    #df['timestamp'] = pd.to_datetime(df['date']) + pd.to_timedelta(df['hour_of_the_day'], unit='h')
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df['date'] = df['timestamp'].dt.date
    df.set_index('timestamp', inplace=True)
    df[target] = df[target].fillna(0)

    # Step 2: Frequency-based aggregation
    if freq == 'D':
         # Select only numeric columns for aggregation
        numeric_cols = df.select_dtypes(include=['number'])
        df = numeric_cols.resample('D').mean()
    elif freq == 'H':
        pass  
    else:
        raise ValueError("Invalid frequency. Use 'H' for hourly or 'D' for daily.")

    filled_values = df[target].values
    timestamps = df.index.to_list()

    # Step 3: ACF to find dominant seasonality period
    acf_vals = acf(filled_values, nlags=min(50, len(filled_values)//2), fft=True)
    peaks, _ = find_peaks(acf_vals)
    dominant_period = peaks[1] if len(peaks) > 1 else (24 if freq == 'H' else 7)

    # STL decomposition
    stl = STL(filled_values, period=dominant_period)
    result = stl.fit()
    trend = result.trend
    seasonal = result.seasonal
    resid = result.resid

    # Step 4: Trend analysis
    x = np.arange(len(trend))
    slope, _, _, _, _ = linregress(x, trend)
    trend_dir = "increasing" if slope > 0 else "decreasing" if slope < 0 else "flat"
    trend_desc = f"The trend is {trend_dir} over time with a slope of {slope:.4f}."

    # Step 5: Seasonality analysis
    seasonal_peak_idx = np.argmax(seasonal)
    seasonal_trough_idx = np.argmin(seasonal)
    peak_time = timestamps[seasonal_peak_idx] if seasonal_peak_idx < len(timestamps) else 'Unknown'
    trough_time = timestamps[seasonal_trough_idx] if seasonal_trough_idx < len(timestamps) else 'Unknown'
    # Compare standard deviation of seasonal component relative to trend
    seasonal_strength = np.std(seasonal) / (np.mean(np.abs(trend)) + 1e-6)
    # If the strength of seasonal component changes significantly with trend level, assume multiplicative
    seasonality_type = "multiplicative" if seasonal_strength > 0.5 else "additive"
    # seasonality_type = "additive" if min(filled_values) > 0 else "multiplicative"
    seasonality_desc = (
        f"The seasonality is {seasonality_type} with a dominant period of {dominant_period} "
        f"{'hours' if freq == 'H' else 'days'}. "
        f"Peaks occur around {peak_time}, and troughs occur around {trough_time}."
    )

    # Step 6: Pattern description (hourly or daily)
    if freq == 'H':
        df['hour'] = df.index.hour
        hourly_avg = df.groupby('hour')[target].mean()
        peak_hour = int(hourly_avg.idxmax())
        trough_hour = int(hourly_avg.idxmin())
        pattern_desc = f"Hourly pattern shows peaks around {peak_hour}:00 and lows around {trough_hour}:00."
    else:
        df['dayofweek'] = df.index.dayofweek
        daily_avg = df.groupby('dayofweek')[target].mean()
        day_map = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        peak_day = day_map[int(daily_avg.idxmax())]
        trough_day = day_map[int(daily_avg.idxmin())]
        pattern_desc = f"Daily pattern shows peaks on {peak_day} and lows on {trough_day}."

    # Step 7: Compile and return results
    return {
        "trend": trend_desc,
        "seasonality": seasonality_desc,
        "pattern": pattern_desc
    }
