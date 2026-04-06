import joblib
import pandas as pd

# Load best models
class_model = joblib.load("models/Random_Forest_class.pkl")
reg_model   = joblib.load("models/Random_Forest_Reg_reg.pkl")

# Example input
data = pd.DataFrame([{
    "Age": 35, "Department": "Sales", "JobRole": "Sales Executive",
    "MonthlyIncome": 6500, "OverTime": "Yes", "YearsAtCompany": 6,
    "WorkLifeBalance": 3
}])

attrition_prob = class_model.predict_proba(data)[0][1]
salary_impact = reg_model.predict(data)[0]

print(f"Attrition Probability: {attrition_prob:.1%}")
print(f"Predicted Salary Impact: ₹{salary_impact:,.2f}")