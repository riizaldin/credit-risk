# =============================================================================
# CREDIT RISK SCORING - STREAMLIT WEB APP
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="Credit Risk Scoring",
    layout="wide"
)

# =============================================================================
# LOAD MODEL
# =============================================================================

@st.cache_resource
def load_model():
    base_dir = Path(__file__).parent.parent
    model = joblib.load(base_dir / "models" / "credit_risk_model.pkl")
    cutoff_config = joblib.load(base_dir / "models" / "cutoff_config.pkl")
    feature_names = joblib.load(base_dir / "models" / "feature_names.pkl")
    return model, cutoff_config['final_cutoff'], feature_names

model, CUTOFF, FEATURE_NAMES = load_model()

# =============================================================================
# CONSTANTS
# =============================================================================

HOME_OPTIONS = ['MORTGAGE', 'OWN', 'RENT', 'OTHER']
VERIFY_OPTIONS = ['Not Verified', 'Source Verified', 'Verified']
PURPOSE_OPTIONS = ['credit_card', 'debt_consolidation', 'educational', 'home_improvement',
                   'house', 'major_purchase', 'medical', 'moving', 'other',
                   'renewable_energy', 'small_business', 'vacation', 'wedding']

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def prepare_features(data):
    """Prepare 46 features for model prediction"""
    
    # Derived features
    income_to_loan = data['annual_inc'] / max(data['loan_amnt'], 1)
    monthly_inc = data['annual_inc'] / 12
    installment_to_income = (data['installment'] * 12) / max(data['annual_inc'], 1)
    credit_history_years = 2024 - data['earliest_cr_line_year']
    
    # Risk flags
    high_dti = 1 if data['dti'] > 20 else 0
    short_emp = 1 if data['emp_length'] < 2 else 0
    high_int = 1 if data['int_rate'] > 15 else 0
    has_delinq = 1 if data['delinq_2yrs'] > 0 else 0
    has_pub = 1 if data['pub_rec'] > 0 else 0
    many_inq = 1 if data['inq_last_6mths'] > 3 else 0
    high_revol = 1 if data['revol_util'] > 80 else 0
    total_flags = high_dti + short_emp + high_int + has_delinq + has_pub + many_inq + high_revol
    
    # Grade to number
    grade_map = {'A':1, 'B':2, 'C':3, 'D':4, 'E':5, 'F':6, 'G':7}
    grade_num = grade_map.get(data['grade'], 4)
    
    # Build features dict
    features = {
        'loan_amnt': data['loan_amnt'],
        'term': data['term'],
        'int_rate': data['int_rate'],
        'installment': data['installment'],
        'annual_inc': data['annual_inc'],
        'dti': data['dti'],
        'open_acc': data['open_acc'],
        'pub_rec': data['pub_rec'],
        'revol_bal': data['revol_bal'],
        'revol_util': data['revol_util'],
        'total_acc': data['total_acc'],
        'delinq_2yrs': data['delinq_2yrs'],
        'inq_last_6mths': data['inq_last_6mths'],
        'pub_rec_bankruptcies': data['pub_rec_bankruptcies'],
        'emp_length_num': data['emp_length'],
        'credit_history_years': credit_history_years,
        'income_to_loan': income_to_loan,
        'monthly_inc': monthly_inc,
        'installment_to_income': installment_to_income,
        'high_dti_flag': high_dti,
        'short_emp_flag': short_emp,
        'high_interest_flag': high_int,
        'has_delinq_flag': has_delinq,
        'has_pub_rec_flag': has_pub,
        'many_inq_flag': many_inq,
        'high_revol_flag': high_revol,
        'grade_num': grade_num,
        'total_risk_flags': total_flags,
        # One-hot: home_ownership
        'home_ownership_MORTGAGE': 1 if data['home_ownership'] == 'MORTGAGE' else 0,
        'home_ownership_OWN': 1 if data['home_ownership'] == 'OWN' else 0,
        'home_ownership_RENT': 1 if data['home_ownership'] == 'RENT' else 0,
        # One-hot: verification_status
        'verification_status_Source Verified': 1 if data['verification_status'] == 'Source Verified' else 0,
        'verification_status_Verified': 1 if data['verification_status'] == 'Verified' else 0,
        # One-hot: purpose
        'purpose_credit_card': 1 if data['purpose'] == 'credit_card' else 0,
        'purpose_debt_consolidation': 1 if data['purpose'] == 'debt_consolidation' else 0,
        'purpose_educational': 1 if data['purpose'] == 'educational' else 0,
        'purpose_home_improvement': 1 if data['purpose'] == 'home_improvement' else 0,
        'purpose_house': 1 if data['purpose'] == 'house' else 0,
        'purpose_major_purchase': 1 if data['purpose'] == 'major_purchase' else 0,
        'purpose_medical': 1 if data['purpose'] == 'medical' else 0,
        'purpose_moving': 1 if data['purpose'] == 'moving' else 0,
        'purpose_other': 1 if data['purpose'] == 'other' else 0,
        'purpose_renewable_energy': 1 if data['purpose'] == 'renewable_energy' else 0,
        'purpose_small_business': 1 if data['purpose'] == 'small_business' else 0,
        'purpose_vacation': 1 if data['purpose'] == 'vacation' else 0,
        'purpose_wedding': 1 if data['purpose'] == 'wedding' else 0,
    }
    
    df = pd.DataFrame([features])
    df = df[FEATURE_NAMES]
    
    risk_flags = {
        'High DTI': high_dti,
        'Short Employment': short_emp,
        'High Interest': high_int,
        'Delinquency': has_delinq,
        'Public Record': has_pub,
        'Many Inquiries': many_inq,
        'High Revolving': high_revol
    }
    
    return df, risk_flags, total_flags

def get_risk_level(pd_value):
    if pd_value <= 0.20:
        return "Low"
    elif pd_value <= 0.40:
        return "Medium"
    elif pd_value <= 0.60:
        return "High"
    else:
        return "Very High"

# =============================================================================
# MAIN APP
# =============================================================================

def main():
    st.title("Credit Risk Scoring System")
    st.markdown(f"**XGBoost Model** | Cutoff: {CUTOFF:.0%}")
    st.divider()
    
    # Sidebar
    with st.sidebar:
        st.header("Model Info")
        st.metric("ROC-AUC", "0.7362")
        st.metric("KS Statistic", "0.3445")
        st.metric("Cutoff", f"{CUTOFF:.0%}")
        st.divider()
        st.header("Business Metrics")
        st.metric("Approval Rate", "60.2%")
        st.metric("Default Rate", "11.0%")
    
    # Form
    st.header("Loan Application")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Loan Info")
        loan_amnt = st.number_input("Loan Amount ($)", 500, 50000, 15000, 500)
        term = st.selectbox("Term (months)", [36, 60])
        int_rate = st.slider("Interest Rate (%)", 5.0, 35.0, 12.0, 0.5)
        installment = st.number_input("Installment ($)", 10.0, 2000.0, 500.0, 10.0)
        grade = st.selectbox("Grade", ['A','B','C','D','E','F','G'], index=1)
        purpose = st.selectbox("Purpose", PURPOSE_OPTIONS, index=1)
    
    with col2:
        st.subheader("Borrower Info")
        annual_inc = st.number_input("Annual Income ($)", 0, 1000000, 75000, 1000)
        emp_length = st.slider("Employment (years)", 0, 40, 5)
        home_ownership = st.selectbox("Home Ownership", HOME_OPTIONS)
        verification_status = st.selectbox("Verification", VERIFY_OPTIONS)
        dti = st.slider("DTI (%)", 0.0, 50.0, 15.0, 0.5)
    
    with col3:
        st.subheader("Credit History")
        delinq_2yrs = st.number_input("Delinquencies (2yr)", 0, 20, 0)
        inq_last_6mths = st.number_input("Inquiries (6mo)", 0, 20, 1)
        open_acc = st.number_input("Open Accounts", 0, 50, 8)
        pub_rec = st.number_input("Public Records", 0, 10, 0)
        pub_rec_bankruptcies = st.number_input("Bankruptcies", 0, 10, 0)
        revol_bal = st.number_input("Revolving Balance ($)", 0, 500000, 5000, 100)
        revol_util = st.slider("Revolving Util (%)", 0.0, 150.0, 35.0, 1.0)
        total_acc = st.number_input("Total Accounts", 0, 100, 15)
        earliest_cr_line_year = st.number_input("First Credit Year", 1970, 2024, 2010)
    
    st.divider()
    
    # Predict
    if st.button("Analyze Risk", type="primary", use_container_width=True):
        
        input_data = {
            'loan_amnt': loan_amnt, 'term': term, 'int_rate': int_rate,
            'installment': installment, 'grade': grade, 'purpose': purpose,
            'annual_inc': annual_inc, 'emp_length': emp_length,
            'home_ownership': home_ownership, 'verification_status': verification_status,
            'dti': dti, 'delinq_2yrs': delinq_2yrs, 'inq_last_6mths': inq_last_6mths,
            'open_acc': open_acc, 'pub_rec': pub_rec, 'pub_rec_bankruptcies': pub_rec_bankruptcies,
            'revol_bal': revol_bal, 'revol_util': revol_util, 'total_acc': total_acc,
            'earliest_cr_line_year': earliest_cr_line_year
        }
        
        features_df, risk_flags, total_flags = prepare_features(input_data)
        pd_value = model.predict_proba(features_df)[0][1]
        decision = "REJECT" if pd_value > CUTOFF else "APPROVE"
        risk_level = get_risk_level(pd_value)
        
        # =====================================================================
        # RESULTS SECTION
        # =====================================================================
        
        st.divider()
        st.header("Assessment Results")
        
        # Main Decision Box
        if decision == "APPROVE":
            st.markdown("""
            <div style="background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%); 
                        padding: 30px; border-radius: 15px; text-align: center; 
                        border: 2px solid #10b981; margin-bottom: 20px;">
                <h1 style="color: #065f46; margin: 0; font-size: 2.5rem;">APPROVED</h1>
                <p style="color: #047857; font-size: 1.1rem; margin-top: 10px;">
                    Loan application meets credit criteria
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%); 
                        padding: 30px; border-radius: 15px; text-align: center; 
                        border: 2px solid #ef4444; margin-bottom: 20px;">
                <h1 style="color: #991b1b; margin: 0; font-size: 2.5rem;">REJECTED</h1>
                <p style="color: #b91c1c; font-size: 1.1rem; margin-top: 10px;">
                    Loan application does not meet credit criteria
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        # Key Metrics Row
        st.markdown("### Key Metrics")
        m1, m2, m3, m4 = st.columns(4)
        
        with m1:
            st.metric("Probability of Default", f"{pd_value:.2%}")
        with m2:
            st.metric("Risk Level", risk_level)
        with m3:
            st.metric("Risk Flags Triggered", f"{total_flags} of 7")
        with m4:
            st.metric("Decision Cutoff", f"{CUTOFF:.0%}")
        
        st.markdown("")
        
        # Risk Flags Analysis
        st.markdown("### Risk Flags Analysis")
        st.caption("Green = Pass | Red = Flag Triggered")
        
        cols = st.columns(7)
        flag_labels = ['High DTI', 'Short Emp', 'High Int', 'Delinq', 'Pub Rec', 'Many Inq', 'High Revol']
        
        for i, (name, val) in enumerate(risk_flags.items()):
            with cols[i]:
                if val:
                    st.markdown(f"""
                    <div style="background: #fef2f2; border: 1px solid #fca5a5; 
                                border-radius: 10px; padding: 15px; text-align: center;">
                        <div style="font-size: 1.2rem; font-weight: bold; color: #991b1b;">X</div>
                        <div style="font-size: 0.8rem; color: #991b1b; font-weight: 600; margin-top: 5px;">
                            {flag_labels[i]}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background: #f0fdf4; border: 1px solid #86efac; 
                                border-radius: 10px; padding: 15px; text-align: center;">
                        <div style="font-size: 1.2rem; font-weight: bold; color: #166534;">OK</div>
                        <div style="font-size: 0.8rem; color: #166534; font-weight: 600; margin-top: 5px;">
                            {flag_labels[i]}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        
        st.markdown("")
        
        # Application Summary & Recommendation
        st.markdown("### Application Summary")
        
        sum_col1, sum_col2 = st.columns(2)
        
        with sum_col1:
            summary_df = pd.DataFrame({
                'Field': ['Loan Amount', 'Term', 'Grade', 'Purpose', 'Interest Rate', 
                          'Annual Income', 'DTI Ratio', 'Employment'],
                'Value': [f"${loan_amnt:,}", f"{term} months", grade, 
                          purpose.replace('_', ' ').title(), f"{int_rate}%",
                          f"${annual_inc:,}", f"{dti}%", f"{emp_length} years"]
            })
            st.dataframe(summary_df, hide_index=True, use_container_width=True)
        
        with sum_col2:
            st.markdown("#### Recommendation")
            
            if decision == "APPROVE":
                if risk_level == "Low":
                    st.success("""
                    **Excellent Risk Profile**  
                    - Standard loan terms apply  
                    - No special monitoring required  
                    - Consider for premium rates
                    """)
                elif risk_level == "Medium":
                    st.info("""
                    **Acceptable Risk Profile**  
                    - Standard monitoring recommended  
                    - Periodic review suggested  
                    - Consider standard rates
                    """)
                else:
                    st.warning("""
                    **Elevated Risk - Approved with Caution**  
                    - Enhanced monitoring required  
                    - Consider higher interest rate  
                    - Limit loan amount if possible
                    """)
            else:
                triggered = [flag_labels[i] for i, (k, v) in enumerate(risk_flags.items()) if v]
                st.error(f"""
                **Application Rejected**  
                - Primary factors: {', '.join(triggered[:3]) if triggered else 'High default probability'}  
                - PD ({pd_value:.1%}) exceeds cutoff ({CUTOFF:.0%})  
                - Consider reapplication after improvement
                """)
        
        # Final Score Card
        st.markdown("---")
        st.markdown(f"""
        <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; 
                    padding: 20px; text-align: center;">
            <span style="font-size: 0.9rem; color: #64748b;">Final Assessment</span><br>
            <span style="font-size: 1.5rem; font-weight: 700; color: #1e293b;">
                {decision} | PD: {pd_value:.2%} | Risk: {risk_level}
            </span>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
