import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# 1. Page Setup
st.set_page_config(page_title="CSAT Predictor Dashboard", layout="wide")

# 2. Load the Champion Model
# We use @st.cache_resource so the model loads only once
@st.cache_resource
def load_assets():
    model = joblib.load('lgbm_csat_model.joblib')
    return model

model = load_assets()

# 3. Define the Exact Feature List from Training
# Ensure these names and the ORDER match your X_train exactly
EXPECTED_FEATURES = [
    'Response_Time', 'Product_Category', 'Issue_Severity', 
    'Feature_4', 'Feature_5', 'Feature_6', 'Feature_7'
]

# 4. Header Section
st.title("📊 Customer Satisfaction (CSAT) Analytics")
st.markdown("""
This dashboard uses a **Tuned LightGBM Model** to predict customer satisfaction scores based on ticket metadata.
""")

# 5. Dashboard Layout (Sidebar for Inputs, Main for Results)
with st.sidebar:
    st.header("Ticket Details")
    
    # User Inputs with Unique Keys
    res_time = st.number_input("Response Time (Hours)", min_value=0.0, value=2.5, key="kb_res")
    prod_cat = st.selectbox("Product Category", options=[0, 1, 2], format_func=lambda x: f"Category {x}", key="kb_cat")
    severity = st.slider("Issue Severity (1-5)", 1, 5, 3, key="kb_sev")
    
    predict_btn = st.button("Generate Prediction", type="primary")

# 6. Main Dashboard Area
col1, col2 = st.columns([1, 2])

if predict_btn:
    # 7. Data Alignment (Filling the 4 missing features with defaults)
    input_dict = {
        'Response_Time': res_time,
        'Product_Category': prod_cat,
        'Issue_Severity': severity,
        'Feature_4': 0, 'Feature_5': 0, 'Feature_6': 0, 'Feature_7': 0
    }
    
    input_df = pd.DataFrame([input_dict])[EXPECTED_FEATURES]
    
    # 8. Run Prediction
    prediction = model.predict(input_df)[0]
    
    with col1:
        st.subheader("Results")
        st.metric(label="Predicted CSAT Score", value=f"{prediction:.2f}/10")
        
        # Color coding the output
        if prediction >= 7:
            st.success("High Satisfaction Predicted")
        elif prediction >= 4:
            st.warning("Average Satisfaction Predicted")
        else:
            st.error("Risk of Dissatisfaction")

    with col2:
        st.subheader("Input Breakdown")
        # Visualization of the inputs provided
        viz_df = pd.DataFrame({
            'Metric': ['Response Time', 'Product Category', 'Severity'],
            'Value': [res_time, prod_cat, severity]
        })
        fig = px.bar(viz_df, x='Metric', y='Value', color='Metric', title="Live Input Analysis")
        st.plotly_chart(fig, use_container_width=True)

else:
    st.info("← Adjust the parameters in the sidebar and click **Generate Prediction** to begin.")