import sys
import os

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.multimodal_predictor_advanced import AdvancedMultimodalPredictor
from src.explainability import (
    explain_ecg_image, 
    explain_ehr_features,
    compute_gradcam_robust,
    overlay_heatmap
)
import tempfile
import cv2
import time

# Page Configuration
st.set_page_config(
    page_title="CardioGuard AI - Advanced",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #ff6b6b 0%, #ee5a6f 100%);
        color: white;
        height: 3em;
        border-radius: 10px;
        border: none;
        font-weight: bold;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.3);
    }
    .risk-card {
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 8px 16px rgba(0,0,0,0.15);
        text-align: center;
        backdrop-filter: blur(10px);
        border: 2px solid rgba(255,255,255,0.2);
    }
    .high-risk { 
        background: linear-gradient(135deg, #ff6b6b 0%, #c92a2a 100%);
        color: white;
    }
    .med-risk { 
        background: linear-gradient(135deg, #ffd93d 0%, #f77f00 100%);
        color: #2d3436;
    }
    .low-risk { 
        background: linear-gradient(135deg, #51cf66 0%, #2f9e44 100%);
        color: white;
    }
    .metric-card {
        background: rgba(255,255,255,0.95);
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
    <div style='text-align: center; padding: 20px; background: rgba(255,255,255,0.1); border-radius: 15px; margin-bottom: 20px;'>
        <h1 style='color: white; margin: 0;'>🫀 CardioGuard AI - Advanced</h1>
        <p style='color: #e0e0e0; font-size: 18px;'>Next-Generation Explainable Multimodal CVD Prediction</p>
        <p style='color: #b0b0b0; font-size: 14px;'>Powered by EfficientNet & Transformer Architecture</p>
    </div>
""", unsafe_allow_html=True)

# Initialize System
@st.cache_resource
def get_predictor():
    return AdvancedMultimodalPredictor(use_fusion=False)

try:
    predictor = get_predictor()
except Exception as e:
    st.error(f"Failed to load models: {str(e)}")
    st.stop()

# Sidebar
with st.sidebar:
    st.markdown("### 📝 Patient Information")
    st.markdown("---")
    
    age = st.slider("Age", 20, 100, 50)
    sex = st.radio("Sex", ["Male", "Female"])
    sex_val = 1 if sex == "Male" else 0
    
    col1, col2 = st.columns(2)
    with col1:
        systolic = st.number_input("Systolic BP", 80, 220, 120)
    with col2:
        diastolic = st.number_input("Diastolic BP", 40, 140, 80)
    
    cholesterol = st.slider("Cholesterol (mg/dL)", 100, 600, 200)
    glucose = st.number_input("Glucose (mg/dL)", 50, 400, 100)
    bmi = st.slider("BMI", 15.0, 50.0, 25.0)
    
    smoking = st.checkbox("Smoker?")
    diabetes = st.checkbox("Diabetic?")
    
    st.markdown("---")
    st.caption("v3.0.0 Advanced | CardioGuard AI")

patient_data = {
    'age': age, 'sex': sex_val, 'systolic_bp': systolic,
    'diastolic_bp': diastolic, 'cholesterol': cholesterol,
    'glucose': glucose, 'bmi': bmi,
    'smoking': int(smoking), 'diabetes': int(diabetes)
}

# Main Area
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 📊 ECG Upload")
    uploaded_file = st.file_uploader("Upload 12-lead ECG Image", type=['png', 'jpg', 'jpeg'])
    
with col2:
    st.markdown("### 🎯 Model Info")
    st.info("""
    **EHR Model:** Tabular Transformer  
    **ECG Model:** EfficientNetB0  
    **Fusion:** Weighted Ensemble
    """)

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded ECG", use_container_width=True)
    
    if st.button("🚀 Analyze Risk Profile", use_container_width=True):
        with st.spinner("🔬 Analyzing with Advanced AI Models..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
            
            try:
                result = predictor.predict_combined(patient_data, tmp_path)
                time.sleep(0.5)
                
                st.markdown("---")
                st.markdown("## 🎯 Analysis Results")
                
                # Risk Cards
                r1, r2, r3 = st.columns(3)
                
                risk_score = result['combined_risk'] * 100
                risk_class = result['risk_level']
                color_cls = "high-risk" if risk_class == "HIGH" else ("med-risk" if risk_class == "MODERATE" else "low-risk")
                
                with r1:
                    st.markdown(f"""
                        <div class="risk-card {color_cls}">
                            <h3>Overall Risk</h3>
                            <h1 style='font-size: 48px; margin: 10px 0;'>{risk_score:.1f}%</h1>
                            <p style='font-size: 20px; font-weight: bold;'>{risk_class}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                with r2:
                    st.markdown(f"""
                        <div class="metric-card">
                            <h4>EHR Risk (Transformer)</h4>
                            <h2 style='color: #667eea;'>{result['ehr_risk']*100:.1f}%</h2>
                        </div>
                    """, unsafe_allow_html=True)
                    st.progress(result['ehr_risk'])
                    
                with r3:
                    st.markdown(f"""
                        <div class="metric-card">
                            <h4>ECG Risk (EfficientNet)</h4>
                            <h2 style='color: #764ba2;'>{result['ecg_risk']*100:.1f}%</h2>
                        </div>
                    """, unsafe_allow_html=True)
                    st.progress(result['ecg_risk'])
                
                # Explainability
                st.markdown("---")
                st.markdown("## 🧠 AI Explainability")
                
                tab1, tab2, tab3 = st.tabs([
                    "🖼️ Visual (Grad-CAM)", 
                    "📊 Feature Importance",
                    "🔬 Advanced XAI"
                ])
                
                with tab1:
                    st.markdown("""
                    **Grad-CAM** highlights ECG regions the AI focused on:
                    - 🔴 **Red/Yellow**: High importance (abnormalities detected)
                    - 🔵 **Blue**: Low importance
                    """)
                    
                    try:
                        # Use new robust explainability
                        heatmap, overlay = explain_ecg_image(
                            predictor.ecg_model, 
                            tmp_path, 
                            method='gradcam'
                        )
                        
                        gc1, gc2, gc3 = st.columns(3)
                        with gc1:
                            st.image(tmp_path, caption="Original ECG", use_container_width=True)
                        with gc2:
                            st.image(overlay, caption="Grad-CAM Heatmap", use_container_width=True)
                        with gc3:
                            # Show heatmap alone
                            fig, ax = plt.subplots(figsize=(4, 4))
                            ax.imshow(heatmap, cmap='jet')
                            ax.axis('off')
                            ax.set_title("Attention Map")
                            st.pyplot(fig)
                            plt.close()
                        
                        st.success("✅ Visual explanation generated successfully!")
                            
                    except Exception as e:
                        st.error(f"Grad-CAM error: {e}")
                        st.info("Trying alternative visualization method...")
                        
                        try:
                            # Fallback to saliency map
                            heatmap, overlay = explain_ecg_image(
                                predictor.ecg_model, 
                                tmp_path, 
                                method='saliency'
                            )
                            
                            gc1, gc2 = st.columns(2)
                            with gc1:
                                st.image(tmp_path, caption="Original ECG", use_container_width=True)
                            with gc2:
                                st.image(overlay, caption="Saliency Map", use_container_width=True)
                            
                            st.success("✅ Saliency map generated as alternative!")
                        except Exception as e2:
                            st.error(f"All visualization methods failed: {e2}")
                
                with tab2:
                    st.markdown("""
                    **Feature Importance** shows how each clinical factor influenced the risk score:
                    - Positive values → Increased risk
                    - Negative values → Decreased risk
                    """)
                    
                    try:
                        features_processed = predictor.preprocess_ehr(patient_data)
                        
                        # Try permutation importance (most reliable)
                        importance = explain_ehr_features(
                            predictor.ehr_model, 
                            features_processed, 
                            predictor.feature_names,
                            method='permutation'
                        )
                        
                        fig, ax = plt.subplots(figsize=(10, 6))
                        feature_df = pd.DataFrame({
                            'Feature': predictor.feature_names,
                            'Impact': importance
                        })
                        feature_df['Impact_Abs'] = feature_df['Impact'].abs()
                        feature_df = feature_df.sort_values('Impact_Abs', ascending=False)
                        
                        # Create color-coded bar plot
                        colors = ['#ff6b6b' if x > 0 else '#51cf66' for x in feature_df['Impact']]
                        ax.barh(feature_df['Feature'], feature_df['Impact'], color=colors)
                        ax.axvline(0, color='black', linestyle='--', linewidth=2)
                        ax.set_xlabel('Impact on Risk Score', fontsize=12, fontweight='bold')
                        ax.set_title('Clinical Feature Contribution Analysis', fontsize=14, fontweight='bold')
                        ax.grid(axis='x', alpha=0.3)
                        
                        st.pyplot(fig)
                        plt.close()
                        
                        st.markdown("#### 🔍 Top Risk Factors:")
                        for idx, row in feature_df.head(5).iterrows():
                            direction = "INCREASED" if row['Impact'] > 0 else "DECREASED"
                            icon = "🔴" if row['Impact'] > 0 else "🟢"
                            color = "red" if row['Impact'] > 0 else "green"
                            st.markdown(f"{icon} **{row['Feature'].upper()}** {direction} risk by **{abs(row['Impact'])*100:.1f}%**")
                        
                        st.success("✅ Feature importance calculated successfully!")
                            
                    except Exception as e:
                        st.error(f"Feature importance error: {e}")
                        st.info("This is likely due to model compatibility. The prediction still works correctly.")
                
                with tab3:
                    st.markdown("### 🔬 Advanced Explainability Methods")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### Integrated Gradients")
                        try:
                            heatmap, overlay = explain_ecg_image(
                                predictor.ecg_model, 
                                tmp_path, 
                                method='integrated_gradients'
                            )
                            st.image(overlay, caption="Integrated Gradients", use_container_width=True)
                            st.success("✅ Generated")
                        except:
                            st.warning("Not available for this model")
                    
                    with col2:
                        st.markdown("#### LIME Explanation")
                        try:
                            features_processed = predictor.preprocess_ehr(patient_data)
                            importance = explain_ehr_features(
                                predictor.ehr_model, 
                                features_processed, 
                                predictor.feature_names,
                                method='lime'
                            )
                            
                            # Show top 3 features
                            top_idx = np.argsort(np.abs(importance))[-3:]
                            for idx in reversed(top_idx):
                                st.write(f"**{predictor.feature_names[idx]}**: {importance[idx]:.3f}")
                            
                            st.success("✅ Generated")
                        except:
                            st.warning("Not available for this model")
                        
            except Exception as e:
                st.error(f"Analysis error: {e}")
            finally:
                os.unlink(tmp_path)
                
else:
    st.info("👆 Please upload an ECG image to begin advanced analysis")
