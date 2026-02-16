"""
Quick diagnostic script to check model outputs
"""
import os
import sys
import numpy as np
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.multimodal_predictor_advanced import AdvancedMultimodalPredictor

print("="*60)
print("DIAGNOSTIC TEST - Checking Model Outputs")
print("="*60)

# Initialize predictor
predictor = AdvancedMultimodalPredictor(use_fusion=False)

# Test patient data
test_patient = {
    'age': 65, 
    'sex': 1, 
    'systolic_bp': 160, 
    'diastolic_bp': 100,
    'cholesterol': 280, 
    'glucose': 150, 
    'smoking': 1, 
    'diabetes': 1, 
    'bmi': 32
}

print("\n1. Testing EHR Prediction...")
print(f"   Patient: {test_patient}")

# Get preprocessed features
features = predictor.preprocess_ehr(test_patient)
print(f"   Preprocessed shape: {features.shape}")
print(f"   Preprocessed values (first 5): {features[0][:5]}")

# Get prediction
ehr_prob = predictor.predict_ehr(test_patient)
print(f"   ✅ EHR Risk Probability: {ehr_prob:.6f}")
print(f"   Risk Percentage: {ehr_prob * 100:.2f}%")

# Test ECG prediction
print("\n2. Testing ECG Prediction...")
ecg_dir = os.path.join(BASE_DIR, 'ecg', 'MAIN_ECG_DATA')
categories = os.listdir(ecg_dir)

for cat in categories[:2]:  # Test first 2 categories
    cat_path = os.path.join(ecg_dir, cat)
    if os.path.isdir(cat_path):
        images = os.listdir(cat_path)
        if images:
            test_img = os.path.join(cat_path, images[0])
            print(f"\n   Testing: {cat}")
            print(f"   Image: {images[0]}")
            
            ecg_risk, ecg_class, ecg_probs = predictor.predict_ecg(test_img)
            print(f"   ✅ ECG Risk: {ecg_risk:.6f} ({ecg_risk * 100:.2f}%)")
            print(f"   Diagnosis: {ecg_class}")
            print(f"   Class probabilities:")
            for cls, prob in zip(predictor.ecg_classes, ecg_probs):
                print(f"      {cls[:30]}: {prob:.4f}")

# Test combined prediction
print("\n3. Testing Combined Prediction...")
test_img_path = os.path.join(ecg_dir, categories[0], os.listdir(os.path.join(ecg_dir, categories[0]))[0])
result = predictor.predict_combined(test_patient, test_img_path)

print(f"\n   FINAL RESULTS:")
print(f"   ✅ Combined Risk: {result['combined_risk']:.6f} ({result['combined_risk'] * 100:.2f}%)")
print(f"   Risk Level: {result['risk_level']}")
print(f"   EHR Component: {result['ehr_risk']:.6f}")
print(f"   ECG Component: {result['ecg_risk']:.6f}")

print("\n" + "="*60)
print("DIAGNOSIS COMPLETE")
print("="*60)
