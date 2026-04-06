"""
Employee Attrition & Salary Impact Predictor
Fixed for latest scikit-learn
"""

import pandas as pd
import numpy as np
import warnings
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score

from sklearn.linear_model import LogisticRegression, LinearRegression, ElasticNet, Perceptron
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings('ignore')

print("🚀 Starting Employee Attrition & Salary Impact Predictor...\n")

os.makedirs('models', exist_ok=True)

# ====================== LOAD DATA ======================
df = pd.read_csv('data/WA_Fn-UseC_-HR-Employee-Attrition.csv')
df = df.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1, errors='ignore')

df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
X = df.drop(['Attrition', 'MonthlyIncome'], axis=1)
y_class = df['Attrition']
y_reg   = df['MonthlyIncome']

print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns\n")

# Preprocessing
cat_cols = ['BusinessTravel', 'Department', 'EducationField', 'Gender', 'JobRole', 'MaritalStatus', 'OverTime']
num_cols = [col for col in X.columns if col not in cat_cols]

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
])

# Train-Test Split
X_train, X_test, y_class_train, y_class_test = train_test_split(X, y_class, test_size=0.2, random_state=42, stratify=y_class)
_, _, y_reg_train, y_reg_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)

# ====================== MODELS ======================
classification_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC(max_iter=1000),
    "Kernel SVM (RBF)": SVC(kernel='rbf', probability=True),
    "Perceptron": Perceptron(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
}

regression_models = {
    "Linear Regression": LinearRegression(),
    "Elastic Net": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
    "Decision Tree Reg": DecisionTreeRegressor(random_state=42),
    "Random Forest Reg": RandomForestRegressor(n_estimators=200, random_state=42),
    "XGBoost Reg": XGBRegressor(random_state=42),
    "Neural Network Reg": MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
}

results_class = {}
results_reg = {}

print("Training Classification Models...\n")
for name, model in classification_models.items():
    pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])
    pipe.fit(X_train, y_class_train)
    pred = pipe.predict(X_test)
    acc = accuracy_score(y_class_test, pred)
    f1 = f1_score(y_class_test, pred, zero_division=0)
    results_class[name] = {'Accuracy': round(acc, 4), 'F1-Score': round(f1, 4)}
    joblib.dump(pipe, f"models/{name.replace(' ', '_')}_class.pkl")
    print(f"✅ {name:25} → Accuracy: {acc:.4f} | F1-Score: {f1:.4f}")

print("\nTraining Regression Models (Salary Impact)...\n")
for name, model in regression_models.items():
    pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])
    pipe.fit(X_train, y_reg_train)
    pred = pipe.predict(X_test)

    # FIXED LINE - Works on all scikit-learn versions
    rmse = mean_squared_error(y_reg_test, pred) ** 0.5
    r2 = r2_score(y_reg_test, pred)

    results_reg[name] = {'RMSE': round(rmse, 2), 'R²': round(r2, 4)}
    joblib.dump(pipe, f"models/{name.replace(' ', '_')}_reg.pkl")
    print(f"✅ {name:25} → RMSE: {rmse:.2f} | R²: {r2:.4f}")

# Save results
pd.DataFrame(results_class).T.to_csv('classification_results.csv')
pd.DataFrame(results_reg).T.to_csv('regression_results.csv')

print("\n🎉 Training Completed Successfully!")
print("📊 Results saved in classification_results.csv and regression_results.csv")
print("💾 All models saved in 'models/' folder")