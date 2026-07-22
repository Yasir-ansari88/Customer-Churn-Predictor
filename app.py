import streamlit as st
import pandas as pd
import joblib as jb

st.set_page_config(page_title = 'Customer Churn Predictor', page_icon="📉", layout="centered")

@st.cache_resource
def load_model():
    model = jb.load("churn_model.pkl")
    reference = jb.load("churn_form_reference.pkl")
    return model, reference

churn_model, churn_ref = load_model()

st.title("📉 Customer Churn Prediction")
st.write("Enter a customer's details to predict whether they are likely to churn.")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, churn_ref["tenure_max"], 12)
    monthly_charges = st.slider("Monthly Charges ($)", 0.0, churn_ref["MonthlyCharges_max"], 65.0)
    total_charges = st.number_input("Total Charges ($)", 0.0, churn_ref["TotalCharges_max"], 800.0)
    senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    gender = st.selectbox("Gender", churn_ref["gender"])
    partner = st.selectbox("Has Partner", churn_ref["Partner"])
    dependents = st.selectbox("Has Dependents", churn_ref["Dependents"])
    phone_service = st.selectbox("Phone Service", churn_ref["PhoneService"])
    multiple_lines = st.selectbox("Multiple Lines", churn_ref["MultipleLines"])
    paperless_billing = st.selectbox("Paperless Billing", churn_ref["PaperlessBilling"])

with col2:
    contract = st.selectbox("Contract Type", churn_ref["Contract"])
    internet_service = st.selectbox("Internet Service", churn_ref["InternetService"])
    online_security = st.selectbox("Online Security", churn_ref["OnlineSecurity"])
    online_backup = st.selectbox("Online Backup", churn_ref["OnlineBackup"])
    device_protection = st.selectbox("Device Protection", churn_ref["DeviceProtection"])
    tech_support = st.selectbox("Tech Support", churn_ref["TechSupport"])
    streaming_tv = st.selectbox("Streaming TV", churn_ref["StreamingTV"])
    streaming_movies = st.selectbox("Streaming Movies", churn_ref["StreamingMovies"])
    payment_method = st.selectbox("Payment Method", churn_ref["PaymentMethod"])

if st.button("Predict Churn", type="primary"):
    input_df = pd.DataFrame([{
        "tenure": tenure, "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
        "SeniorCitizen": senior_citizen, "gender": gender, "Partner": partner,
        "Dependents": dependents, "PhoneService": phone_service, "MultipleLines": multiple_lines,
        "InternetService": internet_service, "OnlineSecurity": online_security,
        "OnlineBackup": online_backup, "DeviceProtection": device_protection,
        "TechSupport": tech_support, "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
        "Contract": contract, "PaperlessBilling": paperless_billing, "PaymentMethod": payment_method,
    }])
    prediction = churn_model.predict(input_df)[0]
    probability = churn_model.predict_proba(input_df)[0][1]

    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ This customer is likely to CHURN (probability: {probability:.1%})")
    else:
        st.success(f"✅ This customer is likely to STAY (churn probability: {probability:.1%})")

    st.progress(float(probability))
    st.caption(f"Churn risk score: {probability:.1%}")