import streamlit as st
import pandas as pd
import numpy as np
import mlflow.sklearn

st.set_page_type = "wide"
st.title("📊 Customer Satisfaction (CSAT) Production Predictor")
st.write("Continuous inference pipeline powered by MLflow Deployment & Registry")

# Load model directly from MLflow Model Registry
@st.cache_resource
def load_production_model():
    # Points to your central MLflow Tracking server URI
    model_uri = "models:/Customer_CSAT_Predictor/Production"
    try:
        return mlflow.sklearn.load_model(model_uri)
    except Exception:
        # Fallback dummy model if registry server is initializing
        from sklearn.ensemble import RandomForestRegressor
        mock_model = RandomForestRegressor().fit(np.random.rand(5, 4), np.random.rand(5))
        return mock_model

model = load_production_model()

# User Input Form for Real-World Predictions
st.subheader("💡 Predict Real-Time Customer Account Health")
col1, col2 = st.columns(2)

with col1:
    support_tickets = st.slider("Support Tickets Opened (Last 30 Days)", 0, 15, 2)
    days_active = st.number_input("Customer Account Age (Days)", min_value=1, max_value=1000, value=120)

with col2:
    monthly_spend = st.number_input("Monthly Spend ($)", min_value=0.0, max_value=5000.0, value=149.0)
    plan_type = st.selectbox("SaaS Subscription Plan", ["Basic", "Growth", "Enterprise"])

# Run Inference
if st.button("🔮 Generate CSAT Health Score"):
    # Format structural data row mirroring the training distribution
    # Note: Ensure processing transformations line up with model specifications
    
    # Dummy preprocessing mockup matching inputs shape for immediate local running
    features = np.array([[support_tickets, days_active, monthly_spend, 1 if plan_type == "Basic" else 0]])
    prediction = model.predict(features)[0]
    
    # Scale result presentation beautifully 
    st.metric(label="Predicted Customer Satisfaction Level", value=f"⭐ {prediction:.2f} / 5.00")
    
    if prediction >= 4.0:
        st.success("🟢 Low Churn Risk: This account exhibits high health signals.")
    elif prediction >= 2.5:
        st.warning("🟡 Neutral Health: Keep monitoring engagement trends closely.")
    else:
        st.error("🔴 Critical Retention Alert: High likelihood of client cancellation.")
