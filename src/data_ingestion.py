"""
Data Ingestion Module
Handles CSV upload, validation, cleaning, and normalization of expense data.
"""

import pandas as pd
from typing import Tuple, List, Optional
from datetime import datetime


# Required columns for expense data
REQUIRED_COLUMNS = ["date", "amount", "description"]


def validate_csv(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate that the CSV has required columns and proper data types.
    
    Args:
        df: DataFrame to validate
        
    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors = []
    
    # Check for required columns (case-insensitive)
    df_columns_lower = [col.lower().strip() for col in df.columns]
    
    for required_col in REQUIRED_COLUMNS:
        if required_col not in df_columns_lower:
            errors.append(f"Missing required column: '{required_col}'")
    
    if errors:
        return False, errors
    
    # Check for empty dataframe
    if df.empty:
        errors.append("CSV file is empty")
        return False, errors
    
    return True, errors


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names to lowercase and strip whitespace.
    
    Args:
        df: DataFrame with columns to normalize
        
    Returns:
        DataFrame with normalized column names
    """
    df.columns = [col.lower().strip() for col in df.columns]
    return df


def clean_amount(amount_str: str) -> Optional[float]:
    """
    Clean and convert amount string to float.
    Handles currency symbols and formatting.
    
    Args:
        amount_str: String representation of amount
        
    Returns:
        Float amount or None if invalid
    """
    if pd.isna(amount_str):
        return None
    
    try:
        # Convert to string and clean
        amount_str = str(amount_str)
        # Remove currency symbols and common formatting
        cleaned = amount_str.replace("$", "").replace(",", "").replace(" ", "")
        cleaned = cleaned.replace("£", "").replace("€", "").replace("₹", "")
        return float(cleaned)
    except (ValueError, AttributeError):
        return None


def parse_date(date_str: str) -> Optional[datetime]:
    """
    Parse date string into datetime object.
    Supports multiple common date formats.
    
    Args:
        date_str: String representation of date
        
    Returns:
        datetime object or None if invalid
    """
    if pd.isna(date_str):
        return None
    
    date_str = str(date_str).strip()
    
    # Common date formats to try
    formats = [
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%d/%m/%Y",
        "%Y/%m/%d",
        "%m-%d-%Y",
        "%d-%m-%Y",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B %Y",
        "%d %b %Y",
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    
    return None


def clean_description(description: str) -> str:
    """
    Clean and normalize expense description.
    
    Args:
        description: Raw description string
        
    Returns:
        Cleaned description string
    """
    if pd.isna(description):
        return ""
    
    # Convert to string, strip whitespace, and normalize spaces
    cleaned = str(description).strip()
    cleaned = " ".join(cleaned.split())  # Normalize multiple spaces
    return cleaned


def process_expenses(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Process and clean expense data.
    
    Args:
        df: Raw DataFrame from CSV
        
    Returns:
        Tuple of (cleaned DataFrame, list of warnings)
    """
    warnings = []
    
    # Normalize column names
    df = normalize_columns(df.copy())
    
    # Validate structure
    is_valid, errors = validate_csv(df)
    if not is_valid:
        raise ValueError(f"Invalid CSV: {'; '.join(errors)}")
    
    # Clean amount column
    df["amount_cleaned"] = df["amount"].apply(clean_amount)
    invalid_amounts = df["amount_cleaned"].isna().sum()
    if invalid_amounts > 0:
        warnings.append(f"{invalid_amounts} rows have invalid amount values")
    
    # Parse date column
    df["date_parsed"] = df["date"].apply(parse_date)
    invalid_dates = df["date_parsed"].isna().sum()
    if invalid_dates > 0:
        warnings.append(f"{invalid_dates} rows have invalid date values")
    
    # Clean descriptions
    df["description_cleaned"] = df["description"].apply(clean_description)
    empty_descriptions = (df["description_cleaned"] == "").sum()
    if empty_descriptions > 0:
        warnings.append(f"{empty_descriptions} rows have empty descriptions")
    
    # Remove rows with critical missing data
    original_count = len(df)
    df = df.dropna(subset=["amount_cleaned", "date_parsed"])
    removed_count = original_count - len(df)
    if removed_count > 0:
        warnings.append(f"Removed {removed_count} rows with missing amount or date")
    
    # Create final cleaned columns
    df["amount"] = df["amount_cleaned"]
    df["date"] = df["date_parsed"]
    df["description"] = df["description_cleaned"]
    
    # Select and order final columns
    final_columns = ["date", "amount", "description"]
    
    # Preserve any additional columns from original data
    extra_columns = [col for col in df.columns 
                    if col not in final_columns 
                    and not col.endswith("_cleaned") 
                    and not col.endswith("_parsed")]
    
    df = df[final_columns + extra_columns]
    
    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)
    
    return df, warnings


def load_csv(file) -> pd.DataFrame:
    """
    Load CSV file into DataFrame.
    
    Args:
        file: File object or path to CSV file
        
    Returns:
        DataFrame with CSV contents
    """
    try:
        df = pd.read_csv(file)
        return df
    except Exception as e:
        raise ValueError(f"Failed to read CSV file: {str(e)}")
