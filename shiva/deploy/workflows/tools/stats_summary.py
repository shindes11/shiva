import pandas as pd 
from typing import Optional
import numpy as np
from datetime import datetime as dt

def stats_summary_tool(json_data, target, window=None, ewma_span=None):
    """
    Generates temporal statistical summaries and rolling metrics for time series data.
    - Computes descriptive statistics.
    - Calculates rolling mean, standard deviation, min/max, and EWMA for trend tracking.
    - Returns a summary of statistics and the last 100 rows of computed rolling metrics.

    Parameters:
    - json_data: A list of dictionaries containing the data.
    - target: The name of the feature (column) to analyze.
    - window: Rolling window size in hours (default: 24).
    - ewma_span: Span for exponentially weighted moving average (default: 12).

    Returns:
    - A dictionary containing summary statistics, rolling/EWMA value ranges, and recent temporal stats.

    Prompt examples:
    - Give a statistical summary of cycletime for last one year  .
    - Show the rolling and EWMA trends for downtime over the last week.
    """

    # Step 1: Load data
    df = pd.DataFrame(json_data)
    final_result = []
    for machine in df['machineid'].unique():
        machine_result={}
        try:
            machine_data_df = df[df['machineid']==machine].copy()
            new_window = min(window if window is not None else 24, len(machine_data_df) // 2)
            new_ewma_span = min(ewma_span if ewma_span is not None else 12, len(machine_data_df) // 2)
            # Step 2: Convert timestamp to datetime and set as index
            machine_data_df['timestamp'] = pd.to_datetime(machine_data_df['timestamp'], unit='ms', utc=True)
           
            machine_data_df = machine_data_df.drop_duplicates(subset='timestamp')
            machine_data_df.set_index('timestamp', inplace=True)
            machine_data_df.sort_index(inplace=True)
            # Step 3: Resample to hourly to ensure regular timestamps
            machine_data_df = machine_data_df.asfreq('h')

            # Step 4: Fill missing values with 0
            machine_data_df[target] = machine_data_df[target].fillna(0)

            # Step 5: Compute zero ratio for summary stats decision
            zero_ratio = (machine_data_df[target] == 0).mean()

            # Step 6: Compute overall summary stats (ignore 0s if they are >30%)
            target_for_summary = machine_data_df[target] if zero_ratio == 0.3 else machine_data_df[target][machine_data_df[target] != 0]

            summary = {
                "count": int(target_for_summary.count()),
                "mean": float(target_for_summary.mean()),
                "median": float(target_for_summary.median()),
                "std": float(target_for_summary.std()),
                "min": float(target_for_summary.min()),
                "max": float(target_for_summary.max()),
                "zero_ratio": round(float(zero_ratio), 3),
                "note": "Summary stats exclude 0s due to high zero ratio" if zero_ratio == 0.3 else "Summary stats include 0s",
                "rolling_window_hours": new_window,
                "ewma_span_hours": new_ewma_span
            }

            # Step 7: Compute rolling and EWMA stats on full data
            stats_df = pd.DataFrame(index=machine_data_df.index)
            stats_df['value'] = machine_data_df[target]
            stats_df['rolling_mean'] = machine_data_df[target].rolling(window=new_window, min_periods=1).mean()
            stats_df['rolling_std'] = machine_data_df[target].rolling(window=new_window, min_periods=1).std()
            stats_df['rolling_min'] = machine_data_df[target].rolling(window=new_window, min_periods=1).min()
            stats_df['rolling_max'] = machine_data_df[target].rolling(window=new_window, min_periods=1).max()
            stats_df['ewma'] = machine_data_df[target].ewm(span=new_ewma_span, adjust=False).mean()

            # Step 9: Generate descriptive range summaries
            rolling_stats_range = {
                "rolling_mean_range": f"Rolling mean ranges from {stats_df['rolling_mean'].min():.2f} to {stats_df['rolling_mean'].max():.2f}",
                "rolling_std_range": f"Rolling standard deviation ranges from {stats_df['rolling_std'].min():.2f} to {stats_df['rolling_std'].max():.2f}",
                "rolling_min_range": f"Rolling minimum ranges from {stats_df['rolling_min'].min():.2f} to {stats_df['rolling_min'].max():.2f}",
                "rolling_max_range": f"Rolling maximum ranges from {stats_df['rolling_max'].min():.2f} to {stats_df['rolling_max'].max():.2f}",
                "ewma_range": f"Exponentially weighted moving average ranges from {stats_df['ewma'].min():.2f} to {stats_df['ewma'].max():.2f}"
            }

            # Step 8: Return recent 100 rows of rolling stats for brevity
            machine_result = {'machine id': machine,
                "temporal stats: ": stats_df.tail(100).reset_index().to_dict(orient='records'),
                "rolling stats summary: ": rolling_stats_range,
                "summary statistics: ": summary
            }
        except Exception as e:
            machine_result = {
                'machine id': machine,
                'error': e
            }
        final_result.append(machine_result)
    return final_result
