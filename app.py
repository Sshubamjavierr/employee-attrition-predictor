import streamlit as st
import joblib
import pandas as pd
import os

# ====================== CUSTOM STYLING (Eye-catching) ======================
st.set_page_config(page_title="Employee Attrition Predictor", layout="wide", page_icon="📊")

st.markdown("""
<style>
    .main {background-color: #f8f9fa;}
    .stButton>button {
        background-color: #00c2a0;
        color: white;
        font-size: 18px;
        height: 60px;
        border-radius: 12px;
    }
    .stButton>button:hover {background-color: #00a88a;}
    .metric-card {background-color: white; padding: 20px; border-radius: 15px; box-shadow: 0 4px 12px rgba(0,0,0,0.1);}
    h1 {color: #1e3a8a;}
    .sidebar .css-1d391kg {background-color: #f1f5f9;}
</style>
""", unsafe_allow_html=True)

# ====================== HEADER ======================
st.title("📊 Employee Attrition & Salary Impact Predictor")
st.markdown("**Multi-Task Machine Learning Project** using 10 Algorithms | Operations & Data Science")

st.success("✅ Models Loaded Successfully | Ready to Predict")

# Load models
@st.cache_resource
def load_models():
    models_dict = {}
    for file in os.listdir('models'):
        if file.endswith('.pkl'):
            key = file.replace('_class.pkl', '').replace('_reg.pkl', '').replace('_', ' ')
            models_dict[key] = joblib.load(os.path.join('models', file))
    return models_dict

models = load_models()

# ====================== SIDEBAR ======================
st.sidebar.header("👤 Employee Details")
st.sidebar.markdown("---")

age = st.sidebar.slider("Age", 18, 60, 35)
department = st.sidebar.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
job_role = st.sidebar.selectbox("Job Role", ["Sales Executive", "Research Scientist", "Laboratory Technician", "Manager"])
monthly_income = st.sidebar.number_input("Current Monthly Income (₹)", 1000, 30000, 6500)
overtime = st.sidebar.selectbox("OverTime", ["Yes", "No"])
years_at_company = st.sidebar.slider("Years at Company", 0, 40, 6)
work_life_balance = st.sidebar.selectbox("WorkLifeBalance", [1, 2, 3, 4])

# ====================== INPUT DATA ======================
input_data = pd.DataFrame([{
    "Age": age, "Department": department, "JobRole": job_role,
    "MonthlyIncome": monthly_income, "OverTime": overtime,
    "YearsAtCompany": years_at_company, "WorkLifeBalance": work_life_balance,
    "BusinessTravel": "Travel_Rarely", "EducationField": "Life Sciences",
    "Gender": "Male", "MaritalStatus": "Married",
    "DistanceFromHome": 10, "Education": 3, "EnvironmentSatisfaction": 3,
    "JobInvolvement": 3, "JobLevel": 2, "JobSatisfaction": 3,
    "MonthlyRate": 14000, "DailyRate": 800, "HourlyRate": 60,
    "NumCompaniesWorked": 1, "PercentSalaryHike": 12, "PerformanceRating": 3,
    "RelationshipSatisfaction": 3, "StockOptionLevel": 1,
    "TotalWorkingYears": 10, "TrainingTimesLastYear": 3,
    "YearsInCurrentRole": 5, "YearsSinceLastPromotion": 2, "YearsWithCurrManager": 5
}])

# ====================== MAIN PREDICTION AREA ======================
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.subheader("🔮 Attrition Prediction")
    if st.button("Predict Attrition", use_container_width=True):
        prob = models["Random Forest"].predict_proba(input_data)[0][1]
        st.metric(label="Attrition Probability", value=f"{prob:.1%}")
        if prob > 0.5:
            st.error("🚨 **High Risk** - Employee is likely to leave")
        else:
            st.success("✅ **Low Risk** - Employee is likely to stay")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.subheader("💰 Salary Impact Prediction")
    if st.button("Predict Salary Impact", use_container_width=True):
        impact = models["Random Forest Reg"].predict(input_data)[0]
        st.metric(label="Predicted Monthly Salary Impact", value=f"₹{impact:,.2f}")
    st.markdown('</div>', unsafe_allow_html=True)

# ====================== PERFORMANCE ======================
st.divider()
st.subheader("📈 Model Performance Comparison")

class_results = pd.read_csv('classification_results.csv', index_col=0)
reg_results = pd.read_csv('regression_results.csv', index_col=0)

tab1, tab2 = st.tabs(["🔍 Classification Models", "💰 Regression Models"])
with tab1:
    st.dataframe(class_results.style.highlight_max(axis=0, color='#00c2a0'))
with tab2:
    st.dataframe(reg_results.style.highlight_max(axis=0, color='#00c2a0'))

st.caption("Made by Sshubam Javierr • MBA in Operations & Data Science")