"""
Vital signs preprocessing module
Handles extraction, time-windowing, cleaning, normalization, and missing value handling
"""
import pandas as pd
import numpy as np
from datetime import timedelta
from typing import Dict, List, Optional
import config


def extract_vitals_last_n_hours(chartevents: pd.DataFrame,
                                icustay_id: int,
                                reference_time: pd.Timestamp,
                                hours: int = 24) -> pd.DataFrame:
    """
    Extract vital signs for a specific ICU stay within the last N hours
    
    Args:
        chartevents: DataFrame with chart events
        icustay_id: ICU stay ID
        reference_time: Reference time point (e.g., ICU discharge or prediction time)
        hours: Number of hours to look back (default 24)
    
    Returns:
        DataFrame with vital signs in the time window
    """
    # Filter for this ICU stay
    stay_vitals = chartevents[chartevents['icustay_id'] == icustay_id].copy()
    
    if len(stay_vitals) == 0:
        return pd.DataFrame()
    
    # Calculate time window
    window_start = reference_time - timedelta(hours=hours)
    
    # Filter by time window
    stay_vitals = stay_vitals[
        (stay_vitals['charttime'] >= window_start) &
        (stay_vitals['charttime'] <= reference_time)
    ].copy()
    
    return stay_vitals


def clean_vital_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean vital sign values by removing outliers and invalid values
    """
    if len(df) == 0:
        return df
    
    df = df.copy()
    
    # Remove rows with null values
    df = df.dropna(subset=['valuenum'])
    
    if len(df) == 0:
        return df
    
    # Define reasonable ranges for each vital (can be adjusted)
    vital_ranges = {
        'HEART RATE': (20, 250),
        'SYSTOLIC BP': (40, 300),
        'DIASTOLIC BP': (20, 200),
        'MEAN BP': (20, 200),
        'SPO2': (0, 100),
        'RESPIRATORY RATE': (5, 60),
        'TEMPERATURE': (30, 45),  # Celsius
        'GLASGOW COMA SCALE': (3, 15)
    }
    
    # Filter out values outside reasonable ranges
    # Build mask by iterating through each vital type
    valid_rows = []
    
    for vital_name, (min_val, max_val) in vital_ranges.items():
        if 'vital_name' not in df.columns:
            # If no vital_name column, keep all rows
            valid_rows.append(df.index.tolist())
            continue
        
        vital_mask = df['vital_name'] == vital_name
        if vital_mask.any():
            vital_rows = df[vital_mask]
            valid_vital_rows = (
                (vital_rows['valuenum'] >= min_val) &
                (vital_rows['valuenum'] <= max_val)
            )
            valid_rows.extend(vital_rows[valid_vital_rows].index.tolist())
    
    # Also keep rows with vital names not in our ranges dict (unknown vitals)
    if 'vital_name' in df.columns:
        unknown_vitals = ~df['vital_name'].isin(vital_ranges.keys())
        valid_rows.extend(df[unknown_vitals].index.tolist())
    else:
        # If no vital_name column, keep all rows
        valid_rows = df.index.tolist()
    
    # Filter to valid rows
    if valid_rows:
        df = df.loc[df.index.isin(valid_rows)].copy()
    else:
        # If no valid rows, return empty dataframe
        return pd.DataFrame()
    
    return df


def normalize_vital_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize vital sign values using z-score normalization per vital type
    """
    df = df.copy()
    
    # Group by vital name and normalize
    for vital_name in df['vital_name'].unique():
        mask = df['vital_name'] == vital_name
        values = df.loc[mask, 'valuenum']
        
        if len(values) > 0:
            mean_val = values.mean()
            std_val = values.std()
            
            if std_val > 0:
                df.loc[mask, 'valuenum_normalized'] = (values - mean_val) / std_val
            else:
                df.loc[mask, 'valuenum_normalized'] = 0
    
    return df


def handle_missing_values(df: pd.DataFrame, 
                         method: str = 'forward_fill') -> pd.DataFrame:
    """
    Handle missing values in time series
    
    Args:
        df: DataFrame with vital signs
        method: 'forward_fill', 'backward_fill', 'interpolate', or 'mean'
    """
    if len(df) == 0:
        return df
    
    df = df.copy()
    df = df.sort_values('charttime')
    
    # Create a time series for each vital
    result_rows = []
    
    for vital_name in df['vital_name'].unique():
        vital_df = df[df['vital_name'] == vital_name].copy()
        
        if method == 'forward_fill':
            vital_df['valuenum'] = vital_df['valuenum'].fillna(method='ffill')
        elif method == 'backward_fill':
            vital_df['valuenum'] = vital_df['valuenum'].fillna(method='bfill')
        elif method == 'interpolate':
            vital_df['valuenum'] = vital_df['valuenum'].interpolate(method='time')
        elif method == 'mean':
            mean_val = vital_df['valuenum'].mean()
            vital_df['valuenum'] = vital_df['valuenum'].fillna(mean_val)
        
        result_rows.append(vital_df)
    
    if result_rows:
        return pd.concat(result_rows, ignore_index=True)
    return df


def aggregate_vitals_by_time(df: pd.DataFrame, 
                            time_window_minutes: int = 60) -> pd.DataFrame:
    """
    Aggregate vital signs by time windows (e.g., hourly averages)
    
    Args:
        df: DataFrame with vital signs
        time_window_minutes: Size of time window in minutes (default 60 = hourly)
    """
    if len(df) == 0:
        return df
    
    df = df.copy()
    
    # Round timestamps to nearest time window
    df['time_window'] = df['charttime'].dt.floor(f'{time_window_minutes}min')
    
    # Aggregate by vital name and time window
    aggregated = df.groupby(['vital_name', 'time_window']).agg({
        'valuenum': ['mean', 'std', 'count'],
        'icustay_id': 'first'
    }).reset_index()
    
    # Flatten column names
    aggregated.columns = [
        'vital_name', 'time_window', 'valuenum_mean', 
        'valuenum_std', 'valuenum_count', 'icustay_id'
    ]
    
    # Fill NaN std with 0
    aggregated['valuenum_std'] = aggregated['valuenum_std'].fillna(0)
    
    return aggregated


def preprocess_vitals_for_patient(chartevents: pd.DataFrame,
                                  icustay_id: int,
                                  reference_time: pd.Timestamp,
                                  hours: int = 24,
                                  aggregate: bool = True) -> pd.DataFrame:
    """
    Complete preprocessing pipeline for a single patient's vital signs
    
    Args:
        chartevents: All chart events
        icustay_id: ICU stay ID
        reference_time: Reference time for time windowing
        hours: Hours to look back
        aggregate: Whether to aggregate by time windows
    
    Returns:
        Preprocessed vital signs DataFrame
    """
    # Extract vitals in time window
    vitals = extract_vitals_last_n_hours(
        chartevents, icustay_id, reference_time, hours
    )
    
    if len(vitals) == 0:
        return pd.DataFrame()
    
    # Clean values
    vitals = clean_vital_values(vitals)
    
    if len(vitals) == 0:
        return pd.DataFrame()
    
    # Handle missing values
    vitals = handle_missing_values(vitals, method='forward_fill')
    
    # Normalize values
    vitals = normalize_vital_values(vitals)
    
    # Aggregate by time if requested
    if aggregate:
        vitals = aggregate_vitals_by_time(vitals, time_window_minutes=60)
    
    return vitals


def format_vitals_as_text(df: pd.DataFrame) -> str:
    """
    Format preprocessed vital signs as a text string for BioBART
    
    Format: "Vital Name: value1, value2, ... (timestamps)"
    """
    if len(df) == 0:
        return "No vital signs available."
    
    text_parts = []
    
    # Group by vital name
    for vital_name in sorted(df['vital_name'].unique()):
        vital_df = df[df['vital_name'] == vital_name].copy()
        vital_df = vital_df.sort_values('time_window' if 'time_window' in vital_df.columns else 'charttime')
        
        # Get values
        if 'valuenum_mean' in vital_df.columns:
            values = vital_df['valuenum_mean'].tolist()
        else:
            values = vital_df['valuenum'].tolist()
        
        # Format as text
        values_str = ", ".join([f"{v:.2f}" for v in values])
        text_parts.append(f"{vital_name}: {values_str}")
    
    return " | ".join(text_parts)

