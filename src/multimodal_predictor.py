import numpy as np
import joblib
import cv2
import os
import tensorflow as tf
from tensorflow.keras.models import load_model

class MultimodalPredictor:
    def __init__(self, ehr_model_path=None, ecg_model_path=None):
        # Default paths relative to this file
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # Paths for EHR CNN artifacts
        if ehr_model_path is None:
            ehr_model_path = os.path.join(base_dir, 'models', 'best_ehr_cnn.h5')
            
        scaler_path = os.path.join(base_dir, 'models', 'ehr_scaler.pkl')
        imputer_path = os.path.join(base_dir, 'models', 'ehr_imputer.pkl')
            
        if ecg_model_path is None:
            ecg_model_path = os.path.join(base_dir, 'models', 'ecg_model.h5')
            
        print(f"Loading EHR CNN model from {ehr_model_path}...")
        self.ehr_model = load_model(ehr_model_path)
        
        print(f"Loading Scaler and Imputer...")
        try:
            self.ehr_scaler = joblib.load(scaler_path)
            self.ehr_imputer = joblib.load(imputer_path)
        except Exception as e:
            print(f"Warning: Could not load scaler/imputer: {e}")
            self.ehr_scaler = None
            self.ehr_imputer = None
        
        print(f"Loading ECG model from {ecg_model_path}...")
        self.ecg_model = load_model(ecg_model_path)
        
        # Load feature names
        try:
            feat_path = os.path.join(base_dir, 'models', 'ehr_feature_names.pkl')
            self.feature_names = joblib.load(feat_path)
        except:
            self.feature_names = ['age', 'sex', 'systolic_bp', 'diastolic_bp', 
                                'cholesterol', 'glucose', 'smoking', 'diabetes', 'bmi']
            
        self.ecg_classes = [
            'Normal',
            'Abnormal Heartbeat',
            'Myocardial Infarction',
            'History of MI'
        ]
        print("✅ Models loaded successfully")

    def preprocess_ehr(self, patient_data):
        """
        Preprocess patient data dictionary into the format required by the 1D CNN.
        Returns: numpy array of shape (1, features, 1) and the intermediate flat scaled array
        """
        # Create array in correct order
        features = []
        for feat in self.feature_names:
            val = patient_data.get(feat, 0) # Default to 0 if missing
            features.append(val)
            
        features_arr = np.array([features]) # Shape (1, 9)
        
        # Impute
        if self.ehr_imputer:
            features_arr = self.ehr_imputer.transform(features_arr)
            
        # Scale
        if self.ehr_scaler:
            features_scaled = self.ehr_scaler.transform(features_arr)
        else:
            features_scaled = features_arr
            
        # Reshape for 1D CNN: (batch, features, 1)
        features_cnn = features_scaled.reshape(features_scaled.shape[0], features_scaled.shape[1], 1)
        
        return features_cnn, features_scaled

    def predict_ehr(self, patient_data):
        """
        patient_data: dict with keys like {'age': 55, 'sex': 1, ...}
        """
        # Preprocess
        features_cnn, _ = self.preprocess_ehr(patient_data)
        
        # Predict
        # Output is (1, 1) prob of class 1
        prob = self.ehr_model.predict(features_cnn, verbose=0)[0][0]
        return prob
    
    def predict_ecg(self, ecg_image_path):
        """Load and predict from ECG image"""
        if not os.path.exists(ecg_image_path):
            raise FileNotFoundError(f"ECG image not found: {ecg_image_path}")
            
        img = cv2.imread(ecg_image_path)
        if img is None:
            raise ValueError("Failed to load image")
            
        img_resized = cv2.resize(img, (128, 128))
        img_normalized = img_resized / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        predictions = self.ecg_model.predict(img_batch, verbose=0)[0]
        
        # Risk calculation:
        # Index 0 is Normal. 
        # Index 1 (Abnormal), 2 (MI), 3 (History MI) are risky.
        # Simple risk is 1.0 - probability of being Normal
        risk_prob = 1.0 - predictions[0]
        
        # Get predicted class name
        pred_idx = np.argmax(predictions)
        pred_class = self.ecg_classes[pred_idx]
        
        return risk_prob, pred_class, predictions
    
    def predict_combined(self, patient_data, ecg_image_path, 
                        ehr_weight=0.4, ecg_weight=0.6):
        """
        Combine EHR and ECG predictions.
        Weights can be adjusted based on clinical trust in each modality.
        """
        ehr_risk = self.predict_ehr(patient_data)
        ecg_risk, ecg_class, ecg_probs = self.predict_ecg(ecg_image_path)
        
        # Weighted average
        combined_risk = (ehr_weight * ehr_risk) + (ecg_weight * ecg_risk)
        
        risk_level = "LOW"
        if combined_risk > 0.7:
            risk_level = "HIGH"
        elif combined_risk > 0.4:
            risk_level = "MODERATE"
            
        return {
            'combined_risk': float(combined_risk),
            'risk_level': risk_level,
            'ehr_risk': float(ehr_risk),
            'ecg_risk': float(ecg_risk),
            'ecg_diagnosis': ecg_class,
            'ecg_probabilities': {k: float(v) for k, v in zip(self.ecg_classes, ecg_probs)}
        }

if __name__ == "__main__":
    # Simple Test
    predictor = MultimodalPredictor()
    
    sample_patient = {
        'age': 65, 'sex': 1, 'systolic_bp': 150, 'diastolic_bp': 95,
        'cholesterol': 260, 'glucose': 140, 'smoking': 1, 'diabetes': 1, 'bmi': 30
    }
    
    # Use a dummy image from the dataset for testing
    test_img_dir = "ecg/MAIN_ECG_DATA/ECG Images of Myocardial Infarction Patients (240x12=2880)"
    if os.path.exists(test_img_dir):
        test_img = os.path.join(test_img_dir, os.listdir(test_img_dir)[0])
        print(f"\nTesting with patient data and image: {test_img}")
        
        result = predictor.predict_combined(sample_patient, test_img)
        print("\nPrediction Result:")
        print("------------------")
        print(f"Combined Risk Score: {result['combined_risk']:.4f}")
        print(f"Risk Level: {result['risk_level']}")
        print(f"EHR Risk Contribution: {result['ehr_risk']:.4f}")
        print(f"ECG Risk Contribution: {result['ecg_risk']:.4f}")
        print(f"ECG Logic Diagnosis: {result['ecg_diagnosis']}")
