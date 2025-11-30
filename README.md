## 📄 README for Insurance Premium Prediction

# 💰 Insurance Premium Prediction

## 📌 Project Overview
This project predicts insurance premium amounts based on customer details such as age, income, health score, lifestyle habits, and policy information.  
It compares multiple ML models and selects the best one automatically.

## 🚀 Features
- Train multiple regression models (Linear Regression, Random Forest, Decision Tree, XGBoost)
- Log experiments and metrics with MLflow
- Save the best model and scaler for deployment
- Interactive Streamlit app for premium prediction
- Model comparison dashboard with performance metrics

## 🛠️ Tech Stack
- **Python** (pandas, numpy, scikit-learn, xgboost)
- **Streamlit** (for UI)
- **MLflow** (for experiment tracking)
- **Joblib/Pickle** (for saving models and scaler)

## 📂 Project Structure
premium-prediction/ │── train_models.py     
# Training script │── Premium_predict.py   
# Streamlit app │── train_cleaned_ML.csv  
# Training dataset │── model_comparison.csv 
# Model performance results │── best_model.pkl      
# Saved best model │── scaler.pkl         
# Saved scaler │── README.md          
# Project documentation
