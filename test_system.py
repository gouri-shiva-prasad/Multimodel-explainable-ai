"""
System Validation Script
Tests all components of the CardioGuard AI system for errors
"""
import os
import sys
import numpy as np

# Add project root to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

def test_imports():
    """Test that all required packages can be imported"""
    print("\n" + "="*50)
    print("Testing Package Imports...")
    print("="*50)
    
    try:
        import numpy
        print("✅ NumPy")
    except Exception as e:
        print(f"❌ NumPy: {e}")
        
    try:
        import pandas
        print("✅ Pandas")
    except Exception as e:
        print(f"❌ Pandas: {e}")
        
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow {tf.__version__}")
    except Exception as e:
        print(f"❌ TensorFlow: {e}")
        
    try:
        import cv2
        print("✅ OpenCV")
    except Exception as e:
        print(f"❌ OpenCV: {e}")
        
    try:
        import shap
        print("✅ SHAP")
    except Exception as e:
        print(f"❌ SHAP: {e}")
        
    try:
        import streamlit
        print("✅ Streamlit")
    except Exception as e:
        print(f"❌ Streamlit: {e}")

def test_models_exist():
    """Check if trained models exist"""
    print("\n" + "="*50)
    print("Checking Model Files...")
    print("="*50)
    
    models_dir = os.path.join(BASE_DIR, 'models')
    required_files = [
        'best_ehr_transformer.h5',
        'ecg_efficientnet.h5',
        'ehr_scaler_advanced.pkl',
        'ehr_imputer_advanced.pkl'
    ]
    
    for file in required_files:
        path = os.path.join(models_dir, file)
        if os.path.exists(path):
            size = os.path.getsize(path) / (1024 * 1024)  # MB
            print(f"✅ {file} ({size:.2f} MB)")
        else:
            print(f"❌ {file} - NOT FOUND")

def test_advanced_predictor():
    """Test the advanced multimodal predictor"""
    print("\n" + "="*50)
    print("Testing Advanced Predictor...")
    print("="*50)
    
    try:
        from src.multimodal_predictor_advanced import AdvancedMultimodalPredictor
        
        predictor = AdvancedMultimodalPredictor(use_fusion=False)
        print("✅ Predictor initialized successfully")
        
        # Test patient data
        test_patient = {
            'age': 55, 'sex': 1, 'systolic_bp': 140, 'diastolic_bp': 90,
            'cholesterol': 220, 'glucose': 100, 'smoking': 0, 'diabetes': 0, 'bmi': 26
        }
        
        # Test EHR prediction
        ehr_risk = predictor.predict_ehr(test_patient)
        print(f"✅ EHR Prediction: {ehr_risk:.4f}")
        
        # Test ECG prediction (if images exist)
        ecg_dir = os.path.join(BASE_DIR, 'ecg', 'MAIN_ECG_DATA')
        test_categories = os.listdir(ecg_dir)
        if test_categories:
            test_cat = os.path.join(ecg_dir, test_categories[0])
            if os.path.isdir(test_cat):
                test_img = os.path.join(test_cat, os.listdir(test_cat)[0])
                ecg_risk, ecg_class, _ = predictor.predict_ecg(test_img)
                print(f"✅ ECG Prediction: {ecg_risk:.4f} ({ecg_class})")
                
                # Test combined prediction
                result = predictor.predict_combined(test_patient, test_img)
                print(f"✅ Combined Risk: {result['combined_risk']:.4f} ({result['risk_level']})")
        
        return True
        
    except Exception as e:
        print(f"❌ Predictor Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_explainability():
    """Test explainability functions"""
    print("\n" + "="*50)
    print("Testing Explainability...")
    print("="*50)
    
    try:
        from src.explainability import compute_gradcam, explain_ehr
        from src.multimodal_predictor_advanced import AdvancedMultimodalPredictor
        import cv2
        
        predictor = AdvancedMultimodalPredictor(use_fusion=False)
        
        # Test Grad-CAM
        ecg_dir = os.path.join(BASE_DIR, 'ecg', 'MAIN_ECG_DATA')
        test_categories = os.listdir(ecg_dir)
        if test_categories:
            test_cat = os.path.join(ecg_dir, test_categories[0])
            if os.path.isdir(test_cat):
                test_img_path = os.path.join(test_cat, os.listdir(test_cat)[0])
                
                img = cv2.imread(test_img_path)
                img = cv2.resize(img, (128, 128))
                img_norm = img / 255.0
                img_batch = np.expand_dims(img_norm, axis=0)
                
                heatmap = compute_gradcam(predictor.ecg_model, img_batch)
                print(f"✅ Grad-CAM: Generated heatmap shape {heatmap.shape}")
        
        # Test SHAP
        test_patient = {
            'age': 55, 'sex': 1, 'systolic_bp': 140, 'diastolic_bp': 90,
            'cholesterol': 220, 'glucose': 100, 'smoking': 0, 'diabetes': 0, 'bmi': 26
        }
        
        features = predictor.preprocess_ehr(test_patient)
        shap_values = explain_ehr(predictor.ehr_model, features, predictor.feature_names)
        print(f"✅ SHAP: Generated {len(shap_values)} feature importance values")
        
        return True
        
    except Exception as e:
        print(f"❌ Explainability Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_ui_components():
    """Test that UI files are valid"""
    print("\n" + "="*50)
    print("Checking UI Files...")
    print("="*50)
    
    ui_files = [
        'web/app_advanced.py',
        'web/app_ui.py'
    ]
    
    for file in ui_files:
        path = os.path.join(BASE_DIR, file)
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # Basic syntax check
                    compile(content, path, 'exec')
                print(f"✅ {file} - Valid Python syntax")
            except SyntaxError as e:
                print(f"❌ {file} - Syntax Error: {e}")
        else:
            print(f"❌ {file} - NOT FOUND")

def main():
    print("\n" + "="*60)
    print("  CardioGuard AI - System Validation")
    print("="*60)
    
    test_imports()
    test_models_exist()
    
    predictor_ok = test_advanced_predictor()
    explainability_ok = test_explainability()
    
    test_ui_components()
    
    print("\n" + "="*60)
    print("  Validation Summary")
    print("="*60)
    
    if predictor_ok and explainability_ok:
        print("✅ All critical systems operational!")
        print("\nYou can now run the application:")
        print("  streamlit run web/app_advanced.py")
    else:
        print("⚠️  Some systems have errors. Please check the output above.")
    
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
