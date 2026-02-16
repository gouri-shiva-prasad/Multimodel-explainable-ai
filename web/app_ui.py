import sys
import os

# Add project root to path so we can import from src
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.multimodal_predictor import MultimodalPredictor
from src.explainability import compute_gradcam, overlay_gradcam, explain_ehr
import tempfile
import cv2
import time

# Page Configuration
st.set_page_config(
    page_title="CardioGuard AI - Explainable",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for aesthetics
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        background-color: #ff4b4b;
        color: white;
        height: 3em;
        border-radius: 10px;
    }
    .risk-card {
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .high-risk { background-color: #ffebee; color: #c62828; }
    .med-risk { background-color: #fff3e0; color: #ef6c00; }
    .low-risk { background-color: #e8f5e9; color: #2e7d32; }
    .explanation-box {
        background-color: white;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #2196F3;
    }
    </style>
""", unsafe_allow_html=True)

# Header
col1, col2 = st.columns([1, 5])
with col1:
    st.image("https://img.icons8.com/color/96/000000/heart-health.png", width=80)
with col2:
    st.title("CardioGuard AI")
    st.markdown("### Explainable Multimodal Cardiovascular Disease Prediction")

# Initialize System
@st.cache_resource
def get_predictor():
    return MultimodalPredictor()

try:
    predictor = get_predictor()
except Exception as e:
    st.error(f"Failed to load models: {str(e)}")
    st.stop()

# --- Sidebar: EHR Data Input ---
st.sidebar.header("📝 Patient Vitals")

age = st.sidebar.slider("Age", 20, 100, 50)
sex = st.sidebar.radio("Sex", ["Male", "Female"])
sex_val = 1 if sex == "Male" else 0

col_sb1, col_sb2 = st.sidebar.columns(2)
systolic = col_sb1.number_input("Systolic BP", 80, 220, 120)
diastolic = col_sb2.number_input("Diastolic BP", 40, 140, 80)

cholesterol = st.sidebar.slider("Cholesterol (mg/dL)", 100, 600, 200)
glucose = st.sidebar.number_input("Glucose (mg/dL)", 50, 400, 100)
bmi = st.sidebar.slider("BMI", 15.0, 50.0, 25.0)

smoking = st.sidebar.checkbox("Smoker?")
diabetes = st.sidebar.checkbox("Diabetic?")

patient_data = {
    'age': age,
    'sex': sex_val,
    'systolic_bp': systolic,
    'diastolic_bp': diastolic,
    'cholesterol': cholesterol,
    'glucose': glucose,
    'bmi': bmi,
    'smoking': int(smoking),
    'diabetes': int(diabetes)
}

# --- Main Area: ECG Upload ---
st.subheader("1. Diagnostic Imaging")
uploaded_file = st.file_uploader("Upload 12-lead ECG Image", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    # Display image
    col_img1, col_img2 = st.columns([1, 2])
    with col_img1:
        st.image(uploaded_file, caption="Uploaded ECG", use_container_width=True)
    
    with col_img2:
        st.info("ECG Image uploaded successfully. Ready for multimodal analysis.")
        analyze_btn = st.button("🚀 Analyze Risk Profile")

    if analyze_btn:
        with st.spinner("Processing EHR data & Analyzing ECG waveforms..."):
            # Save temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
            
            try:
                # Prediction
                result = predictor.predict_combined(patient_data, tmp_path)
                time.sleep(1) # UI effect
                
                # --- Results Dashboard ---
                st.divider()
                st.subheader("🔍 Analysis Results")
                
                # Top Risk Cards
                r_col1, r_col2, r_col3 = st.columns(3)
                
                risk_score = result['combined_risk'] * 100
                risk_class = result['risk_level']
                color_cls = "high-risk" if risk_class == "HIGH" else ("med-risk" if risk_class == "MODERATE" else "low-risk")
                
                with r_col1:
                    st.markdown(f"""
                        <div class="risk-card {color_cls}">
                            <h3>Overall Risk</h3>
                            <h1>{risk_score:.1f}%</h1>
                            <p>{risk_class} LEVEL</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                with r_col2:
                    st.metric("EHR Risk Factor", f"{result['ehr_risk']*100:.1f}%", 
                             help="Risk calculated from tabular patient history")
                    st.progress(result['ehr_risk'])
                    
                with r_col3:
                    st.metric("ECG Anomaly Score", f"{result['ecg_risk']*100:.1f}%",
                             delta=result['ecg_diagnosis'], delta_color="inverse")
                    st.progress(result['ecg_risk'])

                # --- EXPLAINABILITY SECTION ---
                st.divider()
                st.subheader("🧠 Model Explainability (Why this prediction?)")
                
                tab1, tab2 = st.tabs(["🖼️ visual Explanation (Grad-CAM)", "📊 Factor Analysis (SHAP)"])
                
                # Tab 1: Grad-CAM
                with tab1:
                    st.markdown("""
                    **Grad-CAM (Gradient-weighted Class Activation Mapping)** highlights the regions of the ECG 
                    that the AI focused on to detect abnormalities. 
                    - <span style='color:red'>**Red areas**</span> indicate high importance (abnormalities).
                    - **Blue areas** indicate low importance.
                    """, unsafe_allow_html=True)
                    
                    # Compute Grad-CAM
                    try:
                        # 1. Prepare small tensor for MODEL (128x128)
                        img_input = cv2.imread(tmp_path)
                        img_input = cv2.resize(img_input, (128, 128))
                        img_norm = img_input / 255.0
                        img_batch = np.expand_dims(img_norm, axis=0)
                        
                        heatmap = compute_gradcam(predictor.ecg_model, img_batch)
                        
                        # 2. Use original High-Res image for DISPLAY overlay
                        overlay = overlay_gradcam(tmp_path, heatmap)
                        
                        # Show Side-by-Side
                        gc1, gc2 = st.columns(2)
                        with gc1:
                            st.image(tmp_path, caption="Original ECG Input", use_container_width=True)
                        with gc2:
                            st.image(overlay, caption="AI Attention Heatmap (Grad-CAM)", use_container_width=True)
                            
                    except Exception as e:
                        st.error(f"Could not generate Grad-CAM: {e}")

                # Tab 2: SHAP
                with tab2:
                    st.markdown("""
                    **SHAP (SHapley Additive exPlanations)** shows how much each patient factor contributed 
                    to pushing the risk **UP** (Red) or **DOWN** (Blue).
                    """)
                    
                    try:
                        # Prepare data for SHAP
                        # Use the predictor's preprocessing to ensure scaling/reshaping matches the model
                        features_cnn, _ = predictor.preprocess_ehr(patient_data)
                        
                        shap_values = explain_ehr(predictor.ehr_model, features_cnn, predictor.feature_names)
                        
                        # Plot Summary (Bar Chart of Influence)
                        fig, ax = plt.subplots(figsize=(10, 5))
                        
                        # Create a DataFrame for nice plotting
                        feature_importance = pd.DataFrame({
                            'Feature': predictor.feature_names,
                            'Impact': shap_values  # Now guaranteed to be 1D array
                        })
                        
                        feature_importance['Impact_Abs'] = feature_importance['Impact'].abs()
                        feature_importance = feature_importance.sort_values('Impact_Abs', ascending=False)
                        
                        # Plot
                        sns.barplot(data=feature_importance, x='Impact', y='Feature', hue='Impact', 
                                    palette='vlag', ax=ax, dodge=False)
                        ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
                        ax.set_title("Feature Contribution to Risk Score")
                        st.pyplot(fig)
                        
                        # Textual Explanation
                        st.markdown("#### Key Drivers:")
                        top_features = feature_importance.head(3)
                        for _, row in top_features.iterrows():
                            direction = "increased" if row['Impact'] > 0 else "decreased"
                            icon = "⬆️" if row['Impact'] > 0 else "⬇️"
                            st.write(f"{icon} **{row['Feature'].upper()}** {direction} the risk score by {abs(row['Impact']):.3f}")
                            
                    except Exception as e:
                        st.error(f"Could not generate SHAP explanation: {e}")
                        
            except Exception as e:
                st.error(f"Error during analysis: {e}")
            finally:
                os.unlink(tmp_path)
                
else:
    st.info("👆 Please upload an ECG image to start the analysis.")

st.sidebar.markdown("---")
st.sidebar.caption("v2.1.0 1D-CNN Enhanced | CardioGuard AI")
