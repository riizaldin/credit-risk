# =============================================================================
# CREDIT RISK SCORING API
# FastAPI Backend for Credit Risk Prediction
# =============================================================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
from typing import Optional
import os

# =============================================================================
# INITIALIZE APP
# =============================================================================

app = FastAPI(
    title="Credit Risk Scoring API",
    description="API untuk prediksi risiko kredit menggunakan XGBoost Model",
    version="1.0.0"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# LOAD MODEL AND CONFIGURATIONS
# =============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "credit_risk_model.pkl")
CUTOFF_PATH = os.path.join(BASE_DIR, "models", "cutoff_config.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "models", "feature_names.pkl")

# Load model and config
try:
    model = joblib.load(MODEL_PATH)
    cutoff_config = joblib.load(CUTOFF_PATH)
    feature_names = joblib.load(FEATURE_PATH)
    OPTIMAL_CUTOFF = cutoff_config['final_cutoff']
    print(f"Model loaded successfully! Optimal cutoff: {OPTIMAL_CUTOFF}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    OPTIMAL_CUTOFF = 0.50
    feature_names = []

# =============================================================================
# INPUT SCHEMA
# =============================================================================

class LoanApplication(BaseModel):
    """Schema untuk input aplikasi kredit"""
    
    # Informasi Pinjaman
    loan_amnt: float = Field(..., description="Jumlah pinjaman", ge=500, le=50000)
    term: int = Field(..., description="Jangka waktu (36 atau 60 bulan)", ge=36, le=60)
    int_rate: float = Field(..., description="Suku bunga (%)", ge=5, le=35)
    installment: float = Field(..., description="Cicilan bulanan", ge=10)
    grade: str = Field(..., description="Grade pinjaman (A-G)")
    
    # Informasi Peminjam
    annual_inc: float = Field(..., description="Pendapatan tahunan", ge=0)
    emp_length: int = Field(default=0, description="Lama bekerja (tahun)", ge=0, le=50)
    home_ownership: str = Field(..., description="Status kepemilikan rumah")
    
    # Riwayat Kredit
    dti: float = Field(..., description="Debt-to-Income Ratio", ge=0, le=100)
    delinq_2yrs: int = Field(default=0, description="Keterlambatan 2 tahun terakhir", ge=0)
    inq_last_6mths: int = Field(default=0, description="Inquiry 6 bulan terakhir", ge=0)
    open_acc: int = Field(default=0, description="Jumlah akun terbuka", ge=0)
    pub_rec: int = Field(default=0, description="Public records", ge=0)
    revol_bal: float = Field(default=0, description="Revolving balance", ge=0)
    revol_util: float = Field(default=0, description="Revolving utilization (%)", ge=0, le=200)
    total_acc: int = Field(default=0, description="Total akun", ge=0)
    earliest_cr_line_year: int = Field(default=2010, description="Tahun kredit pertama")
    
    class Config:
        json_schema_extra = {
            "example": {
                "loan_amnt": 15000,
                "term": 36,
                "int_rate": 12.5,
                "installment": 500,
                "grade": "B",
                "annual_inc": 75000,
                "emp_length": 5,
                "home_ownership": "RENT",
                "dti": 15.5,
                "delinq_2yrs": 0,
                "inq_last_6mths": 1,
                "open_acc": 8,
                "pub_rec": 0,
                "revol_bal": 5000,
                "revol_util": 35.5,
                "total_acc": 15,
                "earliest_cr_line_year": 2008
            }
        }

# =============================================================================
# RESPONSE SCHEMA
# =============================================================================

class PredictionResponse(BaseModel):
    """Schema untuk response prediksi"""
    
    # Hasil Keputusan
    decision: str
    probability_of_default: float
    risk_level: str
    
    # Detail
    cutoff_used: float
    loan_amount: float
    grade: str
    
    # Risk Flags
    risk_flags: dict
    total_risk_flags: int
    
    # Rekomendasi
    recommendation: str

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_grade_num(grade: str) -> int:
    """Convert grade to numeric"""
    grade_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
    return grade_map.get(grade.upper(), 4)

def get_risk_level(pd_value: float) -> str:
    """Determine risk level based on PD"""
    if pd_value <= 0.20:
        return "Low Risk"
    elif pd_value <= 0.40:
        return "Medium Risk"
    elif pd_value <= 0.60:
        return "High Risk"
    else:
        return "Very High Risk"

def get_recommendation(decision: str, risk_level: str, risk_flags: dict) -> str:
    """Generate recommendation based on analysis"""
    
    if decision == "APPROVE":
        if risk_level == "Low Risk":
            return "Aplikasi layak disetujui. Profil risiko sangat baik."
        elif risk_level == "Medium Risk":
            return "Aplikasi dapat disetujui dengan monitoring standar."
        else:
            return "Aplikasi disetujui namun perlu monitoring ketat."
    else:
        # Identify main risk factors
        high_risks = [k for k, v in risk_flags.items() if v == 1]
        if high_risks:
            risk_str = ", ".join(high_risks[:3])
            return f"Aplikasi DITOLAK. Faktor risiko utama: {risk_str}"
        return "Aplikasi DITOLAK karena probabilitas default tinggi."

def prepare_features(app_data: LoanApplication) -> pd.DataFrame:
    """Prepare features for prediction"""
    
    # Calculate derived features
    income_to_loan = app_data.annual_inc / max(app_data.loan_amnt, 1)
    installment_to_income = (app_data.installment * 12) / max(app_data.annual_inc, 1)
    credit_history_years = 2024 - app_data.earliest_cr_line_year
    
    # Risk flags
    high_dti_flag = 1 if app_data.dti > 20 else 0
    short_emp_flag = 1 if app_data.emp_length < 2 else 0
    high_interest_flag = 1 if app_data.int_rate > 15 else 0
    has_delinq_flag = 1 if app_data.delinq_2yrs > 0 else 0
    has_pub_rec_flag = 1 if app_data.pub_rec > 0 else 0
    many_inq_flag = 1 if app_data.inq_last_6mths > 3 else 0
    high_revol_flag = 1 if app_data.revol_util > 80 else 0
    
    total_risk_flags = (high_dti_flag + short_emp_flag + high_interest_flag + 
                        has_delinq_flag + has_pub_rec_flag + many_inq_flag + high_revol_flag)
    
    # Home ownership encoding
    home_ownership_map = {'RENT': 0, 'OWN': 1, 'MORTGAGE': 2, 'OTHER': 3}
    home_ownership_encoded = home_ownership_map.get(app_data.home_ownership.upper(), 0)
    
    # Create feature dictionary
    features = {
        'loan_amnt': app_data.loan_amnt,
        'term': app_data.term,
        'int_rate': app_data.int_rate,
        'installment': app_data.installment,
        'grade_num': get_grade_num(app_data.grade),
        'annual_inc': app_data.annual_inc,
        'emp_length': app_data.emp_length,
        'home_ownership_encoded': home_ownership_encoded,
        'dti': app_data.dti,
        'delinq_2yrs': app_data.delinq_2yrs,
        'inq_last_6mths': app_data.inq_last_6mths,
        'open_acc': app_data.open_acc,
        'pub_rec': app_data.pub_rec,
        'revol_bal': app_data.revol_bal,
        'revol_util': app_data.revol_util,
        'total_acc': app_data.total_acc,
        'income_to_loan': income_to_loan,
        'installment_to_income': installment_to_income,
        'credit_history_years': credit_history_years,
        'high_dti_flag': high_dti_flag,
        'short_emp_flag': short_emp_flag,
        'high_interest_flag': high_interest_flag,
        'has_delinq_flag': has_delinq_flag,
        'has_pub_rec_flag': has_pub_rec_flag,
        'many_inq_flag': many_inq_flag,
        'high_revol_flag': high_revol_flag,
        'total_risk_flags': total_risk_flags
    }
    
    risk_flags = {
        'high_dti': high_dti_flag,
        'short_employment': short_emp_flag,
        'high_interest': high_interest_flag,
        'has_delinquency': has_delinq_flag,
        'has_public_record': has_pub_rec_flag,
        'many_inquiries': many_inq_flag,
        'high_revolving': high_revol_flag
    }
    
    return pd.DataFrame([features]), risk_flags, total_risk_flags

# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Credit Risk Scoring API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Predict credit risk",
            "/health": "GET - Health check",
            "/model-info": "GET - Model information"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "optimal_cutoff": OPTIMAL_CUTOFF
    }

@app.get("/model-info")
async def model_info():
    """Get model information"""
    return {
        "model_type": "XGBoost Classifier",
        "optimal_cutoff": OPTIMAL_CUTOFF,
        "features_count": len(feature_names) if feature_names else "N/A",
        "metrics": {
            "roc_auc": 0.7362,
            "ks_statistic": 0.3445
        },
        "business_metrics": {
            "approval_rate": "60.2%",
            "default_rate_after_cutoff": "11.0%",
            "expected_profit": "$36.65M"
        }
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_credit_risk(application: LoanApplication):
    """
    Predict credit risk for a loan application
    
    Returns:
    - decision: APPROVE or REJECT
    - probability_of_default: 0-1
    - risk_level: Low/Medium/High/Very High
    - risk_flags: Individual risk indicators
    - recommendation: Action recommendation
    """
    
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Prepare features
        features_df, risk_flags, total_risk_flags = prepare_features(application)
        
        # Get probability of default
        pd_value = model.predict_proba(features_df)[0][1]
        
        # Make decision
        decision = "REJECT" if pd_value > OPTIMAL_CUTOFF else "APPROVE"
        risk_level = get_risk_level(pd_value)
        recommendation = get_recommendation(decision, risk_level, risk_flags)
        
        return PredictionResponse(
            decision=decision,
            probability_of_default=round(pd_value, 4),
            risk_level=risk_level,
            cutoff_used=OPTIMAL_CUTOFF,
            loan_amount=application.loan_amnt,
            grade=application.grade,
            risk_flags=risk_flags,
            total_risk_flags=total_risk_flags,
            recommendation=recommendation
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# =============================================================================
# RUN SERVER
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
