import os
import cv2
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Set paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Fix path to point to root if scripts are in 'scripts/'
PROJECT_ROOT = os.path.dirname(BASE_DIR)

ECG_DATA_DIR = os.path.join(PROJECT_ROOT, 'ecg', 'MAIN_ECG_DATA')

# UPDATED: Point to CNN model
EHR_MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'best_ehr_cnn.h5')
EHR_SCALER_PATH = os.path.join(PROJECT_ROOT, 'models', 'ehr_scaler.pkl')
EHR_IMPUTER_PATH = os.path.join(PROJECT_ROOT, 'models', 'ehr_imputer.pkl')

ECG_MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'ecg_model.h5')

def evaluate_ehr():
    print("\n" + "="*50)
    print("📊 Evaluating EHR Model (1D CNN)")
    print("="*50)
    
    if not os.path.exists(EHR_MODEL_PATH):
        print("❌ EHR Model not found. Please train it first.")
        return

    # Load Model & Artifacts
    model = load_model(EHR_MODEL_PATH)
    scaler = joblib.load(EHR_SCALER_PATH)
    imputer = joblib.load(EHR_IMPUTER_PATH)
    print("✅ Model, Scaler, and Imputer loaded.")

    # Load and Prepare Data (Same logic as training)
    print("Loading datasets...")
    cle = pd.read_csv(os.path.join(PROJECT_ROOT, "Heart_disease_cleveland_new.csv"))
    cle = cle.rename(columns={'age':'age', 'sex':'sex', 'trestbps':'systolic_bp', 
                             'chol':'cholesterol', 'fbs':'glucose', 'num':'target'})
    cle['target'] = cle['target'].apply(lambda x: 1 if x>0 else 0)
    cle['diastolic_bp'] = cle['systolic_bp'] * 0.66
    cle['smoking'] = 0
    cle['bmi'] = np.nan
    cle['diabetes'] = (cle['glucose'] == 1).astype(int)

    fra = pd.read_csv(os.path.join(PROJECT_ROOT, "framingham.csv"))
    fra = fra.rename(columns={'sysBP':'systolic_bp', 'diaBP':'diastolic_bp', 
                             'totChol':'cholesterol', 'glucose':'glucose', 'TenYearCHD':'target'})
    fra['smoking'] = (fra['cigsPerDay'] > 0).astype(int)
    if 'diabetes' not in fra.columns: fra['diabetes'] = 0
    if 'bmi' not in fra.columns and 'BMI' in fra.columns: fra['bmi'] = fra['BMI']
    if 'sex' not in fra.columns: fra['sex'] = fra['male'] if 'male' in fra.columns else np.nan

    car = pd.read_csv(os.path.join(PROJECT_ROOT, "cardio_train.csv"), sep=';')
    car = car.rename(columns={'age':'age', 'gender':'sex', 'ap_hi':'systolic_bp', 
                             'ap_lo':'diastolic_bp', 'cholesterol':'cholesterol', 
                             'gluc':'glucose', 'smoke':'smoking', 'cardio':'target'})
    car['sex'] = car['sex'].apply(lambda x: 1 if x==2 else 0)
    car['age'] = car['age'] / 365
    if 'diabetes' not in car.columns: car['diabetes'] = (car['glucose'] >= 2).astype(int)
    if 'bmi' not in car.columns: car['bmi'] = np.nan

    common_features = ['age', 'sex', 'systolic_bp', 'diastolic_bp', 'cholesterol', 
                       'glucose', 'smoking', 'diabetes', 'bmi', 'target']

    combined = pd.concat([cle[common_features], fra[common_features], car[common_features]], axis=0, ignore_index=True)
    
    X = combined.drop('target', axis=1).values
    y = combined['target'].values

    # Preprocessing
    X = imputer.transform(X)
    X = scaler.transform(X)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # Predict
    print(f"Evaluating on {len(X)} records...")
    loss, acc = model.evaluate(X, y, verbose=0)
    
    print(f"\n🏆 Overall Accuracy: {acc*100:.2f}%")
    
    y_pred_probs = model.predict(X, verbose=0)
    y_pred = (y_pred_probs > 0.5).astype(int)
    
    print("\nDetailed Report:")
    print(classification_report(y, y_pred))
    
    cm = confusion_matrix(y, y_pred)
    print("\nConfusion Matrix:")
    print(cm)


def evaluate_ecg():
    print("\n" + "="*50)
    print("📈 Evaluating ECG Model (Image Data)")
    print("="*50)

    if not os.path.exists(ECG_MODEL_PATH):
        print("❌ ECG Model not found.")
        return 
        
    try:
        model = load_model(ECG_MODEL_PATH)
        print("✅ Model loaded.")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    IMG_SIZE = 128
    CATEGORIES = [
        'Normal Person ECG Images (284x12=3408)',
        'ECG Images of Patient that have abnormal heartbeat (233x12=2796)',
        'ECG Images of Myocardial Infarction Patients (240x12=2880)',
        'ECG Images of Patient that have History of MI (172x12=2064)'
    ]
    
    # Load a sample subset for evaluation (loading all 11k images takes too long for a quick check)
    # We will load 50 random images from each category
    data = []
    labels = []
    samples_per_class = 50 
    
    print(f"Loading {samples_per_class} random test images per category...")
    
    for i, category in enumerate(CATEGORIES):
        path = os.path.join(ECG_DATA_DIR, category)
        if not os.path.exists(path): continue
        
        all_files = os.listdir(path)
        # Randomly select subset
        if len(all_files) > samples_per_class:
            selected_files = np.random.choice(all_files, samples_per_class, replace=False)
        else:
            selected_files = all_files
            
        for img_file in selected_files:
            try:
                img_path = os.path.join(path, img_file)
                img_array = cv2.imread(img_path)
                if img_array is None: continue
                resized_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                data.append(resized_array)
                labels.append(i)
            except Exception:
                pass

    if len(data) == 0:
        print("No images found for evaluation.")
        return

    X_test = np.array(data) / 255.0
    y_test = np.array(labels)
    
    print(f"Evaluating on {len(X_test)} images...")
    
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    print(f"\n🏆 Test Accuracy: {accuracy*100:.2f}%")
    
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    print("\nDetailed Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Abnormal', 'MI', 'History MI']))

if __name__ == "__main__":
    evaluate_ehr()
    evaluate_ecg()
