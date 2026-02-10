"""
Reporting Module
Generates summary metrics, analytics, and visualizations for expense data.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, Optional
from datetime import datetime


def calculate_summary_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculate key summary metrics for expense data.
    
    Args:
        df: DataFrame with expense data
        
    Returns:
        Dictionary of summary metrics
    """
    if df.empty:
        return {
            "total_expenses": 0,
            "total_amount": 0,
            "average_amount": 0,
            "median_amount": 0,
            "min_amount": 0,
            "max_amount": 0,
            "date_range": {"start": None, "end": None},
            "unique_categories": 0
        }
    
    metrics = {
        "total_expenses": len(df),
        "total_amount": round(df["amount"].sum(), 2),
        "average_amount": round(df["amount"].mean(), 2),
        "median_amount": round(df["amount"].median(), 2),
        "min_amount": round(df["amount"].min(), 2),
        "max_amount": round(df["amount"].max(), 2),
        "date_range": {
            "start": df["date"].min().strftime("%Y-%m-%d") if "date" in df.columns else None,
            "end": df["date"].max().strftime("%Y-%m-%d") if "date" in df.columns else None
        }
    }
    
    if "category" in df.columns:
        metrics["unique_categories"] = df["category"].nunique()
    else:
        metrics["unique_categories"] = 0
    
    return metrics


def get_category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get spending breakdown by category.
    
    Args:
        df: DataFrame with 'category' and 'amount' columns
        
    Returns:
        DataFrame with category breakdown
    """
    if df.empty or "category" not in df.columns:
        return pd.DataFrame()
    
    breakdown = df.groupby("category").agg(
        count=("amount", "count"),
        total=("amount", "sum"),
        average=("amount", "mean"),
        percentage=("amount", lambda x: (x.sum() / df["amount"].sum()) * 100)
    ).round(2)
    
    breakdown = breakdown.sort_values("total", ascending=False)
    return breakdown.reset_index()


def get_monthly_spending(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get spending aggregated by month.
    
    Args:
        df: DataFrame with 'date' and 'amount' columns
        
    Returns:
        DataFrame with monthly spending
    """
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()
    
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M")
    
    monthly = df.groupby("month").agg(
        transaction_count=("amount", "count"),
        total_amount=("amount", "sum"),
        average_amount=("amount", "mean")
    ).round(2)
    
    monthly.index = monthly.index.astype(str)
    return monthly.reset_index()


def create_category_pie_chart(df: pd.DataFrame) -> Optional[go.Figure]:
    """
    Create a pie chart of spending by category.
    
    Args:
        df: DataFrame with 'category' and 'amount' columns
        
    Returns:
        Plotly Figure or None if no data
    """
    if df.empty or "category" not in df.columns:
        return None
    
    category_totals = df.groupby("category")["amount"].sum().reset_index()
    
    fig = px.pie(
        category_totals,
        values="amount",
        names="category",
        title="Spending Distribution by Category",
        hole=0.3
    )
    
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(showlegend=True, legend=dict(orientation="h", yanchor="bottom", y=-0.3))
    
    return fig


def create_monthly_bar_chart(df: pd.DataFrame) -> Optional[go.Figure]:
    """
    Create a bar chart of monthly spending.
    
    Args:
        df: DataFrame with 'date' and 'amount' columns
        
    Returns:
        Plotly Figure or None if no data
    """
    monthly = get_monthly_spending(df)
    
    if monthly.empty:
        return None
    
    fig = px.bar(
        monthly,
        x="month",
        y="total_amount",
        title="Monthly Spending Trend",
        labels={"month": "Month", "total_amount": "Total Amount ($)"}
    )
    
    fig.update_layout(xaxis_tickangle=-45)
    
    return fig


def create_category_bar_chart(df: pd.DataFrame) -> Optional[go.Figure]:
    """
    Create a horizontal bar chart of spending by category.
    
    Args:
        df: DataFrame with 'category' and 'amount' columns
        
    Returns:
        Plotly Figure or None if no data
    """
    breakdown = get_category_breakdown(df)
    
    if breakdown.empty:
        return None
    
    fig = px.bar(
        breakdown,
        x="total",
        y="category",
        orientation="h",
        title="Spending by Category",
        labels={"total": "Total Amount ($)", "category": "Category"}
    )
    
    fig.update_layout(yaxis=dict(categoryorder="total ascending"))
    
    return fig


def create_daily_spending_chart(df: pd.DataFrame) -> Optional[go.Figure]:
    """
    Create a line chart of daily spending.
    
    Args:
        df: DataFrame with 'date' and 'amount' columns
        
    Returns:
        Plotly Figure or None if no data
    """
    if df.empty or "date" not in df.columns:
        return None
    
    daily = df.groupby(df["date"].dt.date)["amount"].sum().reset_index()
    daily.columns = ["date", "amount"]
    
    fig = px.line(
        daily,
        x="date",
        y="amount",
        title="Daily Spending Pattern",
        labels={"date": "Date", "amount": "Amount ($)"}
    )
    
    fig.update_traces(mode="lines+markers")
    
    return fig


def generate_expense_report(
    df: pd.DataFrame,
    anomaly_summary: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Generate a comprehensive expense report.
    
    Args:
        df: DataFrame with expense data
        anomaly_summary: Optional anomaly detection summary
        
    Returns:
        Dictionary containing full report data
    """
    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": calculate_summary_metrics(df),
        "category_breakdown": get_category_breakdown(df).to_dict("records") if not df.empty else [],
        "monthly_spending": get_monthly_spending(df).to_dict("records") if not df.empty else [],
        "anomaly_summary": anomaly_summary or {}
    }
    
    return report


def format_currency(amount: float) -> str:
    """
    Format amount as currency string.
    
    Args:
        amount: Numeric amount
        
    Returns:
        Formatted currency string
    """
    return f"${amount:,.2f}"


def get_top_expenses(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Get the top N highest expenses.
    
    Args:
        df: DataFrame with expense data
        n: Number of top expenses to return
        
    Returns:
        DataFrame with top expenses
    """
    if df.empty:
        return pd.DataFrame()
    
    return df.nlargest(n, "amount")[["date", "description", "amount", "category"]].copy() if "category" in df.columns else df.nlargest(n, "amount")[["date", "description", "amount"]].copy()
