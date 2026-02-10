"""
Expense Tracker AI - Streamlit Dashboard
AI-powered expense categorization and anomaly detection.
"""

import streamlit as st
import pandas as pd
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_ingestion import load_csv, process_expenses
from categorization import categorize_expenses, validate_api_connection, EXPENSE_CATEGORIES
from anomaly_detection import run_all_anomaly_detection, get_anomaly_dataframe
from reporting import (
    calculate_summary_metrics,
    create_category_pie_chart,
    create_monthly_bar_chart,
    create_category_bar_chart,
    get_category_breakdown,
    get_top_expenses,
    format_currency
)

# Page configuration
st.set_page_config(
    page_title="Expense Tracker AI",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .anomaly-alert {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if "df_raw" not in st.session_state:
        st.session_state.df_raw = None
    if "df_processed" not in st.session_state:
        st.session_state.df_processed = None
    if "df_categorized" not in st.session_state:
        st.session_state.df_categorized = None
    if "anomaly_results" not in st.session_state:
        st.session_state.anomaly_results = None
    if "processing_warnings" not in st.session_state:
        st.session_state.processing_warnings = []


def render_header():
    """Render the application header."""
    st.markdown('<p class="main-header">💰 Expense Tracker AI</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Upload your expense CSV, automatically categorize with AI, '
        'detect anomalies, and get insights.</p>',
        unsafe_allow_html=True
    )


def render_sidebar():
    """Render the sidebar with API status and settings."""
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # API Status
        st.subheader("API Status")
        is_valid, message = validate_api_connection()
        if is_valid:
            st.success("✅ Groq API Connected")
        else:
            st.warning(f"⚠️ {message}")
            st.info("Add GROQ_API_KEY to your .env file to enable AI categorization.")
        
        st.divider()
        
        # Anomaly Detection Settings
        st.subheader("Anomaly Detection")
        high_value_threshold = st.slider(
            "High Value Threshold (Std Dev)",
            min_value=1.0,
            max_value=4.0,
            value=2.0,
            step=0.5,
            help="Number of standard deviations above mean to flag as high value"
        )
        
        duplicate_tolerance = st.slider(
            "Duplicate Date Tolerance (Days)",
            min_value=0,
            max_value=7,
            value=1,
            help="Number of days within which to detect potential duplicates"
        )
        
        st.divider()
        
        # Categories Reference
        st.subheader("Expense Categories")
        for cat in EXPENSE_CATEGORIES:
            st.write(f"• {cat}")
        
        return high_value_threshold, duplicate_tolerance


def render_upload_section():
    """Render the CSV upload section."""
    st.header("📤 Upload Expense Data")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="Upload a CSV file with columns: date, amount, description"
        )
    
    with col2:
        st.info(
            "**Required columns:**\n"
            "- `date` - Transaction date\n"
            "- `amount` - Transaction amount\n"
            "- `description` - Transaction description"
        )
    
    return uploaded_file


def process_uploaded_file(uploaded_file):
    """Process the uploaded CSV file."""
    try:
        # Load CSV
        df_raw = load_csv(uploaded_file)
        st.session_state.df_raw = df_raw
        
        # Process and clean
        df_processed, warnings = process_expenses(df_raw)
        st.session_state.df_processed = df_processed
        st.session_state.processing_warnings = warnings
        
        if warnings:
            with st.expander("⚠️ Processing Warnings", expanded=False):
                for warning in warnings:
                    st.warning(warning)
        
        st.success(f"✅ Successfully loaded {len(df_processed)} expenses!")
        return True
        
    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")
        return False


def render_categorization_section():
    """Render the AI categorization section."""
    st.header("🤖 AI Categorization")
    
    if st.session_state.df_processed is None:
        st.info("Upload a CSV file first to enable categorization.")
        return
    
    df = st.session_state.df_processed
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        if st.button("🚀 Categorize Expenses", type="primary", use_container_width=True):
            with st.spinner("Categorizing expenses with AI..."):
                progress_bar = st.progress(0)
                
                def update_progress(progress):
                    progress_bar.progress(progress)
                
                df_categorized = categorize_expenses(df, progress_callback=update_progress)
                st.session_state.df_categorized = df_categorized
                progress_bar.empty()
                st.success("✅ Categorization complete!")
                st.rerun()
    
    with col2:
        if st.session_state.df_categorized is not None:
            st.write(f"**{len(st.session_state.df_categorized)}** expenses categorized")


def render_data_table(key_prefix: str = "default"):
    """Render the categorized expense data table."""
    st.header("📊 Expense Data")
    
    df = st.session_state.df_categorized if st.session_state.df_categorized is not None else st.session_state.df_processed
    
    if df is None:
        st.info("No data to display. Upload a CSV file to get started.")
        return
    
    # Filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if "category" in df.columns:
            categories = ["All"] + sorted(df["category"].unique().tolist())
            selected_category = st.selectbox("Filter by Category", categories, key=f"{key_prefix}_category")
        else:
            selected_category = "All"
    
    with col2:
        min_amount = st.number_input("Min Amount", value=0.0, step=10.0, key=f"{key_prefix}_min")
    
    with col3:
        max_amount = st.number_input("Max Amount", value=float(df["amount"].max()), step=10.0, key=f"{key_prefix}_max")
    
    # Apply filters
    filtered_df = df.copy()
    if selected_category != "All" and "category" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["category"] == selected_category]
    filtered_df = filtered_df[(filtered_df["amount"] >= min_amount) & (filtered_df["amount"] <= max_amount)]
    
    # Display table
    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
            "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "description": st.column_config.TextColumn("Description"),
            "category": st.column_config.TextColumn("Category")
        }
    )
    
    st.caption(f"Showing {len(filtered_df)} of {len(df)} expenses")


def render_anomaly_section(high_value_threshold: float, duplicate_tolerance: int):
    """Render the anomaly detection section."""
    st.header("🔍 Anomaly Detection")
    
    df = st.session_state.df_categorized if st.session_state.df_categorized is not None else st.session_state.df_processed
    
    if df is None:
        st.info("Upload and process data first to detect anomalies.")
        return
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        if st.button("🔎 Detect Anomalies", type="secondary", use_container_width=True):
            with st.spinner("Analyzing for anomalies..."):
                results = run_all_anomaly_detection(
                    df,
                    high_value_threshold=high_value_threshold,
                    duplicate_date_tolerance=duplicate_tolerance
                )
                st.session_state.anomaly_results = results
                st.rerun()
    
    # Display results
    if st.session_state.anomaly_results is not None:
        results = st.session_state.anomaly_results
        summary = results["summary"]
        
        # Summary metrics
        cols = st.columns(4)
        cols[0].metric("Total Anomalies", summary["total_anomalies"])
        cols[1].metric("High Value", summary["high_value_count"])
        cols[2].metric("Potential Duplicates", summary["duplicate_count"])
        cols[3].metric("Category Outliers", summary["category_outlier_count"])
        
        # Anomaly details
        anomaly_df = get_anomaly_dataframe(results)
        
        if not anomaly_df.empty:
            st.subheader("Flagged Transactions")
            st.dataframe(
                anomaly_df[["date", "description", "amount", "anomaly_type", "anomaly_reason"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                    "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
                    "anomaly_type": st.column_config.TextColumn("Type"),
                    "anomaly_reason": st.column_config.TextColumn("Reason")
                }
            )
        else:
            st.success("✅ No anomalies detected!")
        
        # Frequency anomalies
        if results["frequency_anomalies"]:
            st.subheader("⚡ Frequency Alerts")
            for alert in results["frequency_anomalies"]:
                st.warning(alert["message"])


def render_analytics_section():
    """Render the analytics and reporting section."""
    st.header("📈 Analytics & Insights")
    
    df = st.session_state.df_categorized if st.session_state.df_categorized is not None else st.session_state.df_processed
    
    if df is None:
        st.info("Upload data to see analytics.")
        return
    
    # Summary metrics
    metrics = calculate_summary_metrics(df)
    
    cols = st.columns(4)
    cols[0].metric("Total Expenses", metrics["total_expenses"])
    cols[1].metric("Total Amount", format_currency(metrics["total_amount"]))
    cols[2].metric("Average", format_currency(metrics["average_amount"]))
    cols[3].metric("Highest", format_currency(metrics["max_amount"]))
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Category pie chart
        pie_chart = create_category_pie_chart(df)
        if pie_chart:
            st.plotly_chart(pie_chart, use_container_width=True)
        else:
            st.info("Categorize expenses to see distribution chart.")
    
    with col2:
        # Monthly bar chart
        bar_chart = create_monthly_bar_chart(df)
        if bar_chart:
            st.plotly_chart(bar_chart, use_container_width=True)
        else:
            st.info("Not enough data for monthly trend.")
    
    # Category breakdown table
    if "category" in df.columns:
        st.subheader("Category Breakdown")
        breakdown = get_category_breakdown(df)
        if not breakdown.empty:
            st.dataframe(
                breakdown,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "category": "Category",
                    "count": "# Transactions",
                    "total": st.column_config.NumberColumn("Total", format="$%.2f"),
                    "average": st.column_config.NumberColumn("Average", format="$%.2f"),
                    "percentage": st.column_config.NumberColumn("% of Total", format="%.1f%%")
                }
            )
    
    # Top expenses
    st.subheader("Top 10 Highest Expenses")
    top_expenses = get_top_expenses(df, 10)
    if not top_expenses.empty:
        st.dataframe(
            top_expenses,
            use_container_width=True,
            hide_index=True,
            column_config={
                "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "amount": st.column_config.NumberColumn("Amount", format="$%.2f")
            }
        )


def main():
    """Main application entry point."""
    init_session_state()
    render_header()
    
    # Sidebar settings
    high_value_threshold, duplicate_tolerance = render_sidebar()
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📤 Upload",
        "🤖 Categorize",
        "🔍 Anomalies",
        "📈 Analytics"
    ])
    
    with tab1:
        uploaded_file = render_upload_section()
        if uploaded_file is not None:
            if st.session_state.df_raw is None or st.button("🔄 Re-process File"):
                process_uploaded_file(uploaded_file)
        render_data_table(key_prefix="upload")
    
    with tab2:
        render_categorization_section()
        if st.session_state.df_categorized is not None:
            render_data_table(key_prefix="categorize")
    
    with tab3:
        render_anomaly_section(high_value_threshold, duplicate_tolerance)
    
    with tab4:
        render_analytics_section()


if __name__ == "__main__":
    main()
