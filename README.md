# Expense Tracker AI

An AI-powered expense tracking and analysis dashboard built with Streamlit, featuring automatic expense categorization using Groq LLM and intelligent anomaly detection.

## Features

- **CSV Upload & Validation**: Import expense data with automatic data cleaning and validation
- **AI Categorization**: Automatically categorize expenses using Groq LLM (Llama 3.1)
- **Anomaly Detection**: Identify unusual patterns including:
  - High-value transactions
  - Potential duplicates
  - Category outliers
  - Unusual transaction frequency
- **Analytics Dashboard**: Interactive visualizations and summary metrics
- **Reporting**: Category breakdowns, monthly trends, and top expenses

## Project Structure

```
expense-tracker-ai/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── .env.example             # Environment variables template
├── .gitignore               # Git ignore rules
├── README.md                # This file
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py    # CSV loading and data processing
│   ├── categorization.py    # Groq LLM integration
│   ├── anomaly_detection.py # Anomaly detection algorithms
│   └── reporting.py         # Analytics and visualization
├── data/
│   └── sample_expenses.csv  # Sample data for testing
└── tests/
    └── __init__.py
```

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd expense-tracker-ai
```

### 2. Create Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Groq API

1. Create an account at [Groq Console](https://console.groq.com)
2. Generate an API key
3. Create a `.env` file from the template:

```bash
copy .env.example .env
```

4. Add your API key to `.env`:

```
GROQ_API_KEY=your_api_key_here
```

### 5. Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage

### 1. Upload Expense Data

Upload a CSV file with the following required columns:
- `date` - Transaction date (supports multiple formats)
- `amount` - Transaction amount
- `description` - Transaction description

### 2. Categorize Expenses

Click "Categorize Expenses" to automatically categorize transactions using AI.

**Supported Categories:**
- Travel
- Meals & Dining
- Software & Subscriptions
- Utilities
- Office Supplies
- Equipment
- Professional Services
- Marketing & Advertising
- Entertainment
- Healthcare
- Insurance
- Miscellaneous

### 3. Detect Anomalies

Click "Detect Anomalies" to identify:
- Unusually high-value transactions
- Potential duplicate entries
- Category spending outliers
- Days with unusual transaction frequency

### 4. View Analytics

Explore interactive charts and summary statistics:
- Spending distribution by category (pie chart)
- Monthly spending trends (bar chart)
- Category breakdown table
- Top 10 highest expenses

## Technical Details

### AI Categorization (Groq LLM)

The system uses Groq's Llama 3.1 8B model for categorization:
- Structured prompts with explicit category list
- Low temperature (0.1) for consistent outputs
- Validation and fallback handling for unknown responses

### Anomaly Detection

Four detection methods are implemented:
1. **Statistical High Value**: Transactions exceeding mean + N standard deviations
2. **Duplicate Detection**: Same amount and similar description within N days
3. **Category Outliers**: Transactions unusually high within their category
4. **Frequency Analysis**: Days with transaction counts exceeding 3x average

## Sample Data

A sample CSV file is included at `data/sample_expenses.csv` for testing.

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GROQ_API_KEY` | Groq API key for LLM access | Yes (for AI features) |

## Dependencies

- **pandas**: Data processing and analysis
- **streamlit**: Web application framework
- **groq**: Groq LLM API client
- **python-dotenv**: Environment variable management
- **plotly**: Interactive visualizations

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request
