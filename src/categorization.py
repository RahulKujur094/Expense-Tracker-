"""
AI Categorization Module
Uses Groq LLM to automatically categorize expenses based on descriptions.
"""

import os
from typing import List, Optional
import pandas as pd
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Standard expense categories
EXPENSE_CATEGORIES = [
    "Travel",
    "Meals & Dining",
    "Software & Subscriptions",
    "Utilities",
    "Office Supplies",
    "Equipment",
    "Professional Services",
    "Marketing & Advertising",
    "Entertainment",
    "Healthcare",
    "Insurance",
    "Miscellaneous"
]


def get_groq_client() -> Optional[Groq]:
    """
    Initialize and return Groq client.
    
    Returns:
        Groq client or None if API key not configured
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


def categorize_single_expense(
    client: Groq,
    description: str,
    amount: float,
    model: str = "llama-3.1-8b-instant"
) -> str:
    """
    Categorize a single expense using Groq LLM.
    
    Args:
        client: Groq client instance
        description: Expense description
        amount: Expense amount
        model: Groq model to use
        
    Returns:
        Category string
    """
    categories_list = "\n".join(f"- {cat}" for cat in EXPENSE_CATEGORIES)
    
    prompt = f"""You are an expense categorization assistant. Categorize the following expense into exactly one of these categories:

{categories_list}

Expense Details:
- Description: {description}
- Amount: ${amount:.2f}

Respond with ONLY the category name, nothing else. Choose the most appropriate category from the list above."""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise expense categorization assistant. Always respond with exactly one category name from the provided list."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_tokens=50
        )
        
        category = response.choices[0].message.content.strip()
        
        # Validate response is a known category
        if category in EXPENSE_CATEGORIES:
            return category
        
        # Try to match partial/fuzzy category names
        category_lower = category.lower()
        for known_cat in EXPENSE_CATEGORIES:
            if known_cat.lower() in category_lower or category_lower in known_cat.lower():
                return known_cat
        
        # Default to Miscellaneous if category not recognized
        return "Miscellaneous"
        
    except Exception as e:
        print(f"Error categorizing expense: {e}")
        return "Miscellaneous"


def categorize_expenses(
    df: pd.DataFrame,
    progress_callback=None
) -> pd.DataFrame:
    """
    Categorize all expenses in a DataFrame using Groq LLM.
    
    Args:
        df: DataFrame with 'description' and 'amount' columns
        progress_callback: Optional callback function for progress updates
        
    Returns:
        DataFrame with added 'category' column
    """
    client = get_groq_client()
    
    if client is None:
        # Return with default category if no API key
        df = df.copy()
        df["category"] = "Uncategorized (No API Key)"
        return df
    
    df = df.copy()
    categories = []
    total = len(df)
    
    for idx, row in df.iterrows():
        description = row.get("description", "")
        amount = row.get("amount", 0)
        
        category = categorize_single_expense(client, description, amount)
        categories.append(category)
        
        if progress_callback:
            progress_callback((idx + 1) / total)
    
    df["category"] = categories
    return df


def get_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate summary statistics by category.
    
    Args:
        df: DataFrame with 'category' and 'amount' columns
        
    Returns:
        DataFrame with category summaries
    """
    if "category" not in df.columns:
        return pd.DataFrame()
    
    summary = df.groupby("category").agg(
        transaction_count=("amount", "count"),
        total_amount=("amount", "sum"),
        average_amount=("amount", "mean"),
        min_amount=("amount", "min"),
        max_amount=("amount", "max")
    ).round(2)
    
    summary = summary.sort_values("total_amount", ascending=False)
    return summary.reset_index()


def validate_api_connection() -> tuple[bool, str]:
    """
    Test the Groq API connection.
    
    Returns:
        Tuple of (is_valid, message)
    """
    client = get_groq_client()
    
    if client is None:
        return False, "GROQ_API_KEY not found in environment variables"
    
    try:
        # Simple test request
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": "Say 'OK'"}],
            max_tokens=10
        )
        return True, "API connection successful"
    except Exception as e:
        return False, f"API connection failed: {str(e)}"
