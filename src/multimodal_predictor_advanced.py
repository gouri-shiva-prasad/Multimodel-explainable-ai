import numpy as np
import joblib
import cv2
import os
import tensorflow as tf
from tensorflow.keras.models import load_model, Model

class AdvancedMultimodalPredictor:
    def __init__(self, ehr_model_path=None, ecg_model_path=None, use_fusion=False):
        # Default paths relative to this file
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # Paths for Advanced Models
        if ehr_model_path is None:
            ehr_model_path = os.path.join(base_dir, 'models', 'best_ehr_transformer.h5')
            
        scaler_path = os.path.join(base_dir, 'models', 'ehr_scaler_advanced.pkl')
        imputer_path = os.path.join(base_dir, 'models', 'ehr_imputer_advanced.pkl')
            
        if ecg_model_path is None:
            ecg_model_path = os.path.join(base_dir, 'models', 'ecg_efficientnet.h5')
            
        print(f"Loading Advanced EHR Transformer from {ehr_model_path}...")
        self.ehr_model = load_model(ehr_model_path)
        
        print(f"Loading Scaler and Imputer...")
        try:
            self.ehr_scaler = joblib.load(scaler_path)
            self.ehr_imputer = joblib.load(imputer_path)
        except Exception as e:
            print(f"Warning: Could not load scaler/imputer: {e}")
            self.ehr_scaler = None
            self.ehr_imputer = None
        
        print(f"Loading EfficientNet ECG model from {ecg_model_path}...")
        self.ecg_model = load_model(ecg_model_path)
        
        # Extract feature extractors (before final classification layer)
        # For EHR Transformer: Get output before final Dense layer
        self.ehr_feature_extractor = Model(
            inputs=self.ehr_model.input,
            outputs=self.ehr_model.layers[-3].output  # Before dropout and final dense
        )
        
        # For EfficientNet: Get output after GlobalAveragePooling
        # Find the GlobalAveragePooling2D layer
        gap_layer = None
        for layer in self.ecg_model.layers:
            if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
                gap_layer = layer
                break
        
        if gap_layer:
            self.ecg_feature_extractor = Model(
                inputs=self.ecg_model.input,
                outputs=gap_layer.output
            )
        else:
            # Fallback: use layer before final dense
            self.ecg_feature_extractor = Model(
                inputs=self.ecg_model.input,
                outputs=self.ecg_model.layers[-4].output
            )
        
        # Load feature names
        try:
            feat_path = os.path.join(base_dir, 'models', 'ehr_feature_names.pkl')
            self.feature_names = joblib.load(feat_path)
        except:
            self.feature_names = ['age', 'sex', 'systolic_bp', 'diastolic_bp', 
                                'cholesterol', 'glucose', 'smoking', 'diabetes', 'bmi']
            
        self.ecg_classes = [
            'ECG Images of Myocardial Infarction Patients (240x12=2880)',
            'ECG Images of Patient that have History of MI (172x12=2064)',
            'ECG Images of Patient that have abnormal heartbeat (233x12=2796)',
            'Normal Person ECG Images (284x12=3408)'
        ]
        
        self.use_fusion = use_fusion
        if use_fusion:
            print("Loading Cross-Modal Attention Fusion model...")
            from src.fusion_model import build_cross_modal_attention_fusion
            # Get feature dimensions
            ehr_dim = self.ehr_feature_extractor.output_shape[-1]
            ecg_dim = self.ecg_feature_extractor.output_shape[-1]
            self.fusion_model = build_cross_modal_attention_fusion(ehr_dim, ecg_dim)
            print(f"Fusion model created (EHR dim: {ehr_dim}, ECG dim: {ecg_dim})")
        
        print("✅ Advanced Models loaded successfully")

    def preprocess_ehr(self, patient_data):
        """
        Preprocess patient data dictionary.
        Returns: numpy array ready for Transformer model
        """
        features = []
        for feat in self.feature_names:
            val = patient_data.get(feat, 0)
            features.append(val)
            
        features_arr = np.array([features])
        
        if self.ehr_imputer:
            features_arr = self.ehr_imputer.transform(features_arr)
            
        if self.ehr_scaler:
            features_scaled = self.ehr_scaler.transform(features_arr)
        else:
            features_scaled = features_arr
            
        return features_scaled

    def predict_ehr(self, patient_data):
        """
        Predict using EHR Transformer model
        """
        features = self.preprocess_ehr(patient_data)
        prob = self.ehr_model.predict(features, verbose=0)[0][0]
        return prob
    
    def predict_ecg(self, ecg_image_path):
        """Load and predict from ECG image using EfficientNet"""
        if not os.path.exists(ecg_image_path):
            raise FileNotFoundError(f"ECG image not found: {ecg_image_path}")
            
        img = cv2.imread(ecg_image_path)
        if img is None:
            raise ValueError("Failed to load image")
        
        # EfficientNet expects RGB 0-255
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (128, 128))
        img_batch = np.expand_dims(img_resized, axis=0)
        
        predictions = self.ecg_model.predict(img_batch, verbose=0)[0]
        
        # IMPROVED Risk calculation
        # Weight different abnormalities by severity
        # MI = highest risk, History of MI = high, Abnormal = moderate, Normal = low
        risk_weights = [1.0, 0.8, 0.6, 0.0]  # MI, History, Abnormal, Normal
        
        # Calculate weighted risk score
        risk_prob = sum(predictions[i] * risk_weights[i] for i in range(len(predictions)))
        
        # Ensure minimum risk if any abnormality detected
        if predictions[3] < 0.7:  # If not confidently normal
            risk_prob = max(risk_prob, 0.5)  # Minimum 50% risk
        
        pred_idx = np.argmax(predictions)
        pred_class = self.ecg_classes[pred_idx]
        
        return risk_prob, pred_class, predictions
    
    def predict_combined(self, patient_data, ecg_image_path, 
                        ehr_weight=0.5, ecg_weight=0.5):  # Equal weights now
        """
        Combine EHR and ECG predictions.
        If use_fusion=True, uses Cross-Modal Attention.
        Otherwise uses weighted average.
        """
        if self.use_fusion:
            # Extract features
            ehr_features = self.ehr_feature_extractor.predict(
                self.preprocess_ehr(patient_data), verbose=0
            )
            
            img = cv2.imread(ecg_image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img, (128, 128))
            img_batch = np.expand_dims(img_resized, axis=0)
            
            ecg_features = self.ecg_feature_extractor.predict(img_batch, verbose=0)
            
            # Fusion prediction
            combined_risk = self.fusion_model.predict(
                [ehr_features, ecg_features], verbose=0
            )[0][0]
            
            # Get individual predictions for display
            ehr_risk = self.ehr_model.predict(self.preprocess_ehr(patient_data), verbose=0)[0][0]
            ecg_risk, ecg_class, ecg_probs = self.predict_ecg(ecg_image_path)
            
        else:
            # Standard weighted fusion
            ehr_risk = self.predict_ehr(patient_data)
            ecg_risk, ecg_class, ecg_probs = self.predict_ecg(ecg_image_path)
            combined_risk = (ehr_weight * ehr_risk) + (ecg_weight * ecg_risk)
        
        # IMPROVED Risk stratification with more sensitive thresholds
        risk_level = "LOW"
        if combined_risk > 0.6:  # Lowered from 0.7
            risk_level = "HIGH"
        elif combined_risk > 0.35:  # Lowered from 0.4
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
    # Test
    predictor = AdvancedMultimodalPredictor(use_fusion=False)
    
    sample_patient = {
        'age': 65, 'sex': 1, 'systolic_bp': 150, 'diastolic_bp': 95,
        'cholesterol': 260, 'glucose': 140, 'smoking': 1, 'diabetes': 1, 'bmi': 30
    }
    
    test_img_dir = "ecg/MAIN_ECG_DATA/ECG Images of Myocardial Infarction Patients (240x12=2880)"
    if os.path.exists(test_img_dir):
        test_img = os.path.join(test_img_dir, os.listdir(test_img_dir)[0])
        print(f"\nTesting with patient data and image: {test_img}")
        
        result = predictor.predict_combined(sample_patient, test_img)
        print("\nPrediction Result:")
        print("------------------")
        print(f"Combined Risk Score: {result['combined_risk']:.4f}")
        print(f"Risk Level: {result['risk_level']}")
        print(f"EHR Risk: {result['ehr_risk']:.4f}")
        print(f"ECG Risk: {result['ecg_risk']:.4f}")
        print(f"ECG Diagnosis: {result['ecg_diagnosis']}")
