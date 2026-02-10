"""
Anomaly Detection Module
Identifies unusual patterns, duplicates, and high-value expenses.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
from datetime import timedelta


def detect_high_value_expenses(
    df: pd.DataFrame,
    std_threshold: float = 2.0
) -> pd.DataFrame:
    """
    Detect unusually high-value expenses using statistical analysis.
    
    Args:
        df: DataFrame with 'amount' column
        std_threshold: Number of standard deviations above mean to flag
        
    Returns:
        DataFrame of flagged high-value expenses
    """
    if df.empty or "amount" not in df.columns:
        return pd.DataFrame()
    
    mean_amount = df["amount"].mean()
    std_amount = df["amount"].std()
    
    if std_amount == 0:
        return pd.DataFrame()
    
    threshold = mean_amount + (std_threshold * std_amount)
    
    high_value = df[df["amount"] > threshold].copy()
    high_value["anomaly_type"] = "High Value"
    high_value["anomaly_reason"] = high_value["amount"].apply(
        lambda x: f"Amount ${x:.2f} exceeds threshold ${threshold:.2f} (mean + {std_threshold} std dev)"
    )
    
    return high_value


def detect_duplicate_expenses(
    df: pd.DataFrame,
    date_tolerance_days: int = 1
) -> pd.DataFrame:
    """
    Detect potential duplicate expenses based on date, amount, and description.
    
    Args:
        df: DataFrame with date, amount, and description columns
        date_tolerance_days: Number of days within which to consider duplicates
        
    Returns:
        DataFrame of potential duplicate expenses
    """
    if df.empty:
        return pd.DataFrame()
    
    duplicates = []
    df_sorted = df.sort_values("date").reset_index(drop=True)
    
    for i in range(len(df_sorted)):
        for j in range(i + 1, len(df_sorted)):
            row_i = df_sorted.iloc[i]
            row_j = df_sorted.iloc[j]
            
            # Check if dates are within tolerance
            date_diff = abs((row_j["date"] - row_i["date"]).days)
            if date_diff > date_tolerance_days:
                break  # Since sorted by date, no more matches possible
            
            # Check for same amount and similar description
            if row_i["amount"] == row_j["amount"]:
                desc_i = str(row_i.get("description", "")).lower()
                desc_j = str(row_j.get("description", "")).lower()
                
                if desc_i == desc_j or _similarity_ratio(desc_i, desc_j) > 0.8:
                    dup_entry = row_j.copy()
                    dup_entry["anomaly_type"] = "Potential Duplicate"
                    dup_entry["anomaly_reason"] = (
                        f"Similar to transaction on {row_i['date'].strftime('%Y-%m-%d')} "
                        f"with same amount ${row_i['amount']:.2f}"
                    )
                    duplicates.append(dup_entry)
    
    if not duplicates:
        return pd.DataFrame()
    
    return pd.DataFrame(duplicates)


def _similarity_ratio(s1: str, s2: str) -> float:
    """
    Calculate simple similarity ratio between two strings.
    
    Args:
        s1: First string
        s2: Second string
        
    Returns:
        Similarity ratio between 0 and 1
    """
    if not s1 or not s2:
        return 0.0
    
    # Simple word overlap similarity
    words1 = set(s1.lower().split())
    words2 = set(s2.lower().split())
    
    if not words1 or not words2:
        return 0.0
    
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    
    return intersection / union if union > 0 else 0.0


def detect_category_anomalies(
    df: pd.DataFrame,
    std_threshold: float = 2.0
) -> pd.DataFrame:
    """
    Detect unusual spending patterns within categories.
    
    Args:
        df: DataFrame with 'category' and 'amount' columns
        std_threshold: Number of standard deviations to flag
        
    Returns:
        DataFrame of category anomalies
    """
    if df.empty or "category" not in df.columns:
        return pd.DataFrame()
    
    anomalies = []
    
    for category in df["category"].unique():
        cat_df = df[df["category"] == category]
        
        if len(cat_df) < 3:  # Need enough data points
            continue
        
        mean_amount = cat_df["amount"].mean()
        std_amount = cat_df["amount"].std()
        
        if std_amount == 0:
            continue
        
        threshold = mean_amount + (std_threshold * std_amount)
        
        high_in_category = cat_df[cat_df["amount"] > threshold].copy()
        
        for _, row in high_in_category.iterrows():
            anomaly_row = row.copy()
            anomaly_row["anomaly_type"] = "Category Outlier"
            anomaly_row["anomaly_reason"] = (
                f"Amount ${row['amount']:.2f} is unusually high for '{category}' "
                f"(avg: ${mean_amount:.2f})"
            )
            anomalies.append(anomaly_row)
    
    if not anomalies:
        return pd.DataFrame()
    
    return pd.DataFrame(anomalies)


def detect_frequency_anomalies(
    df: pd.DataFrame,
    window_days: int = 7,
    threshold_multiplier: float = 3.0
) -> List[Dict[str, Any]]:
    """
    Detect unusual frequency of transactions in time windows.
    
    Args:
        df: DataFrame with 'date' column
        window_days: Size of the rolling window in days
        threshold_multiplier: Multiplier for average to flag anomaly
        
    Returns:
        List of frequency anomaly descriptions
    """
    if df.empty or "date" not in df.columns:
        return []
    
    # Group by date and count transactions
    daily_counts = df.groupby(df["date"].dt.date).size()
    
    if len(daily_counts) < 3:
        return []
    
    avg_daily = daily_counts.mean()
    threshold = avg_daily * threshold_multiplier
    
    anomalies = []
    for date, count in daily_counts.items():
        if count > threshold:
            anomalies.append({
                "date": date,
                "transaction_count": count,
                "average_daily": round(avg_daily, 1),
                "message": f"Unusual activity: {count} transactions on {date} (avg: {avg_daily:.1f}/day)"
            })
    
    return anomalies


def run_all_anomaly_detection(
    df: pd.DataFrame,
    high_value_threshold: float = 2.0,
    duplicate_date_tolerance: int = 1
) -> Dict[str, Any]:
    """
    Run all anomaly detection algorithms on the expense data.
    
    Args:
        df: DataFrame with expense data
        high_value_threshold: Std dev threshold for high value detection
        duplicate_date_tolerance: Days tolerance for duplicate detection
        
    Returns:
        Dictionary containing all detected anomalies
    """
    results = {
        "high_value": pd.DataFrame(),
        "duplicates": pd.DataFrame(),
        "category_outliers": pd.DataFrame(),
        "frequency_anomalies": [],
        "summary": {
            "total_anomalies": 0,
            "high_value_count": 0,
            "duplicate_count": 0,
            "category_outlier_count": 0,
            "frequency_anomaly_count": 0
        }
    }
    
    if df.empty:
        return results
    
    # High value detection
    results["high_value"] = detect_high_value_expenses(df, high_value_threshold)
    results["summary"]["high_value_count"] = len(results["high_value"])
    
    # Duplicate detection
    results["duplicates"] = detect_duplicate_expenses(df, duplicate_date_tolerance)
    results["summary"]["duplicate_count"] = len(results["duplicates"])
    
    # Category outliers (only if categorized)
    if "category" in df.columns:
        results["category_outliers"] = detect_category_anomalies(df, high_value_threshold)
        results["summary"]["category_outlier_count"] = len(results["category_outliers"])
    
    # Frequency anomalies
    results["frequency_anomalies"] = detect_frequency_anomalies(df)
    results["summary"]["frequency_anomaly_count"] = len(results["frequency_anomalies"])
    
    # Total count
    results["summary"]["total_anomalies"] = (
        results["summary"]["high_value_count"] +
        results["summary"]["duplicate_count"] +
        results["summary"]["category_outlier_count"] +
        results["summary"]["frequency_anomaly_count"]
    )
    
    return results


def get_anomaly_dataframe(anomaly_results: Dict[str, Any]) -> pd.DataFrame:
    """
    Combine all anomaly DataFrames into a single DataFrame.
    
    Args:
        anomaly_results: Results from run_all_anomaly_detection
        
    Returns:
        Combined DataFrame of all anomalies
    """
    dfs = []
    
    if not anomaly_results["high_value"].empty:
        dfs.append(anomaly_results["high_value"])
    
    if not anomaly_results["duplicates"].empty:
        dfs.append(anomaly_results["duplicates"])
    
    if not anomaly_results["category_outliers"].empty:
        dfs.append(anomaly_results["category_outliers"])
    
    if not dfs:
        return pd.DataFrame()
    
    combined = pd.concat(dfs, ignore_index=True)
    
    # Remove duplicate entries (same transaction flagged multiple times)
    if "date" in combined.columns and "amount" in combined.columns:
        combined = combined.drop_duplicates(
            subset=["date", "amount", "description"],
            keep="first"
        )
    
    return combined
