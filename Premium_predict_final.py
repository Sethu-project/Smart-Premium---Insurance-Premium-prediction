import streamlit as st
import pandas as pd
import pickle
import mlflow.sklearn
import json
import numpy as np

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Insurance Premium Prediction",
    layout="wide"
)

# =====================================================
# CUSTOM UI STYLING (YELLOW THEME)
# =====================================================
st.markdown("""
<style>
.main {
    background-color: #fff8dc;
    padding: 2rem;
}

h1, h2, h3 {
    color: #92400e;
}

div[data-testid="column"] {
    padding: 12px;
}

button[kind="primary"] {
    background-color: #facc15;
    color: black;
    font-weight: bold;
    border-radius: 8px;
}

div.stAlert-success {
    background-color: #fef3c7;
    color: #78350f;
}

[data-testid="stDataFrame"] {
    background-color: #fffbeb;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD BEST MODEL
# =====================================================
try:
    info = json.load(open("best_model_info.json"))
    best_run_id = info["best_run_id"]
    best_model_name = info["best_model_name"]
    mlflow_path = f"runs:/{best_run_id}/{best_model_name}"
    model = mlflow.sklearn.load_model(mlflow_path)
except:
    model = pickle.load(open("best_model.pkl", "rb"))
    best_model_name = open("best_model_name.txt").read()

# =====================================================
# TITLE
# =====================================================
st.title("💰 Insurance Premium Prediction")
st.write(f"### 🚀 Best Model Used: **{best_model_name}**")

# =====================================================
# INPUT SECTION
# =====================================================
st.header("🧾 Enter Customer Details")

col1, col2, col3, col4 = st.columns([1.2, 1.2, 1.2, 1])

# Mappings
gender_map = {"Male": 0, "Female": 1}
marital_map = {"Divorced": 0, "Married": 1, "Single": 2}
education_map = {"Highschool": 0, "Bachelor's": 1, "Masters": 2, "Ph.D.": 3}
occupation_map = {"Employed": 0, "Self-employed": 1, "Un-employed": 2}
location_map = {"Rural": 0, "Suburban": 1, "Urban": 2}
policy_map = {"Basic": 0, "Comprehensive": 1, "Premium": 2}
feedback_map = {"Poor": 0, "Average": 1, "Good": 2}
smoking_map = {"No": 0, "Yes": 1}
exercise_map = {"Daily": 0, "Weekly": 1, "Monthly": 2, "Rarely": 3}
property_map = {"Apartment": 0, "Condo": 1, "House": 2}

with col1:
    Age = st.number_input("Age", 18, 100, 30)
    Gender = gender_map[st.selectbox("Gender", gender_map.keys())]
    Annual_Income = st.number_input("Annual Income", 10000, 5000000, 500000)
    Marital_Status = marital_map[st.selectbox("Marital Status", marital_map.keys())]
    Number_of_Dependents = st.number_input("Number of Dependents", 0, 10, 1)
    Education_Level = education_map[st.selectbox("Education Level", education_map.keys())]

with col2:
    Occupation = occupation_map[st.selectbox("Occupation", occupation_map.keys())]
    Health_Score = st.slider("Health Score", 0.0, 100.0, 70.0)
    Location = location_map[st.selectbox("Location", location_map.keys())]
    Policy_Type = policy_map[st.selectbox("Policy Type", policy_map.keys())]
    Previous_Claims = st.number_input("Previous Claims", 0, 10, 0)
    Vehicle_Age = st.number_input("Vehicle Age (Years)", 0, 30, 5)

with col3:
    Credit_Score = st.number_input("Credit Score", 300, 900, 650)
    Insurance_Duration = st.number_input("Insurance Duration (Years)", 1, 30, 5)
    Customer_Feedback = feedback_map[st.selectbox("Customer Feedback", feedback_map.keys())]
    Smoking_Status = smoking_map[st.selectbox("Smoking Habit", smoking_map.keys())]
    Exercise_Frequency = exercise_map[st.selectbox("Exercise Frequency", exercise_map.keys())]
    Property_Type = property_map[st.selectbox("Property Type", property_map.keys())]

with col4:
    Policy_Year = st.number_input("Policy Year", 2000, 2035, 2024)
    Policy_Month = st.number_input("Policy Month", 1, 12, 1)
    Policy_Date = st.number_input("Policy Date", 1, 31, 1)

# =====================================================
# PREPARE INPUT DATA
# =====================================================
input_data = pd.DataFrame([{
    "Age": Age,
    "Gender": Gender,
    "Annual Income": Annual_Income,
    "Marital Status": Marital_Status,
    "Number of Dependents": Number_of_Dependents,
    "Education Level": Education_Level,
    "Occupation": Occupation,
    "Health Score": Health_Score,
    "Location": Location,
    "Policy Type": Policy_Type,
    "Previous Claims": Previous_Claims,
    "Vehicle Age": Vehicle_Age,
    "Credit Score": Credit_Score,
    "Insurance Duration": Insurance_Duration,
    "Customer Feedback": Customer_Feedback,
    "Smoking Status": Smoking_Status,
    "Exercise Frequency": Exercise_Frequency,
    "Property Type": Property_Type,
    "Policy day": Policy_Date,
    "Policy month": Policy_Month,
    "Policy year": Policy_Year
}])

# =====================================================
# PREDICTION
# =====================================================
if st.button("💰 Predict Premium Amount"):
    prediction = model.predict(input_data)[0]

    st.markdown("""
    <div style="
        background-color:#fde68a;
        padding:30px;
        border-radius:18px;
        text-align:center;
        font-size:28px;
        font-weight:bold;
        color:#78350f;
        margin-top:20px;">
        💰 Predicted Insurance Premium<br><br>
        ₹ {:.2f}
    </div>
    """.format(prediction), unsafe_allow_html=True)

# =====================================================
# MODEL COMPARISON
# =====================================================
st.write("## 📊 Model Performance Comparison")

df = pd.read_csv("model_comparison.csv")

if "RMSE" not in df.columns:
    df["RMSE"] = np.sqrt(df["MSE"])

st.dataframe(
    df[["Model", "MSE", "MAE", "RMSE", "R2"]],
    use_container_width=True
)
