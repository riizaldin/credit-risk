# Credit Risk Scoring System

A machine learning-based credit risk assessment system using Lending Club data.

## Project Structure

```
credit_risk/
|-- app/
|   |-- main.py              # FastAPI backend
|   |-- streamlit_app.py     # Streamlit web interface
|-- data/
|   |-- processed/           # Processed data files
|   |-- raw/                 # Raw data files
|-- models/
|   |-- credit_risk_model.pkl    # Trained XGBoost model
|   |-- cutoff_config.pkl        # Optimal cutoff configuration
|   |-- feature_names.pkl        # Feature list
|-- notebooks/
|   |-- 01_data_exploration.ipynb
|   |-- 02_feature_engineering.ipynb
|   |-- 03_modeling.ipynb
|   |-- 04_business_decision.ipynb
|-- requirements.txt
|-- README.md
```

## Model Performance

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.7362 |
| KS Statistic | 0.3445 |
| Optimal Cutoff | 0.50 |
| Approval Rate | 60.2% |
| Default Rate | 11.0% |

## Installation

1. Create virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Application

### Option 1: FastAPI Backend

```bash
cd app
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Access API docs at: http://localhost:8000/docs

### Option 2: Streamlit Web App

```bash
cd app
streamlit run streamlit_app.py
```

Access web app at: http://localhost:8501

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root - API info |
| `/health` | GET | Health check |
| `/model-info` | GET | Model information |
| `/predict` | POST | Credit risk prediction |

## Risk Levels

| Level | Probability of Default |
|-------|----------------------|
| Low Risk | PD <= 20% |
| Medium Risk | 20% < PD <= 40% |
| High Risk | 40% < PD <= 60% |
| Very High Risk | PD > 60% |

## Decision Rule

```
IF Probability of Default > 0.50 THEN REJECT
ELSE APPROVE
```

## Features Used

The model uses 27 features including:
- Loan information (amount, term, interest rate, grade)
- Borrower profile (income, employment, home ownership)
- Credit history (DTI, delinquencies, inquiries)
- Derived risk flags (7 binary indicators)

## Author

Credit Risk Scoring Project
