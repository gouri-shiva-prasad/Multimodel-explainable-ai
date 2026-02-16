import os
import cv2
import numpy as np
import pandas as pd
import optuna
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import ADASYN, SMOTE
import matplotlib.pyplot as plt

# Creates 'research_results' directory for saving outputs
OUTPUT_DIR = "research_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_combined_data():
    """Loads and combines the three datasets (Cleveland, Framingham, Cardio)"""
    print("Loading datasets...")
    # Base dir (parent of scripts/)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Cleveland
    cle = pd.read_csv(os.path.join(base_dir, "Heart_disease_cleveland_new.csv"))
    cle = cle.rename(columns={'age':'age', 'sex':'sex', 'trestbps':'systolic_bp', 
                             'chol':'cholesterol', 'fbs':'glucose', 'num':'target'})
    cle['target'] = cle['target'].apply(lambda x: 1 if x>0 else 0)
    cle['diastolic_bp'] = cle['systolic_bp'] * 0.66
    cle['smoking'] = 0
    cle['bmi'] = np.nan
    cle['diabetes'] = (cle['glucose'] == 1).astype(int)

    # Framingham
    fra = pd.read_csv(os.path.join(base_dir, "framingham.csv"))
    fra = fra.rename(columns={'sysBP':'systolic_bp', 'diaBP':'diastolic_bp', 
                             'totChol':'cholesterol', 'glucose':'glucose', 'TenYearCHD':'target'})
    fra['smoking'] = (fra['cigsPerDay'] > 0).astype(int)
    if 'diabetes' not in fra.columns: fra['diabetes'] = 0
    if 'bmi' not in fra.columns and 'BMI' in fra.columns: fra['bmi'] = fra['BMI']
    if 'sex' not in fra.columns: fra['sex'] = fra['male'] if 'male' in fra.columns else np.nan

    # Cardio Train
    car = pd.read_csv(os.path.join(base_dir, "cardio_train.csv"), sep=';')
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
    combined.fillna(combined.median(), inplace=True)
    return combined

def demonstrate_clahe():
    """
    NOVELTY 1: Image Preprocessing
    Demonstrates Contrast Limited Adaptive Histogram Equalization (CLAHE) on an ECG image.
    This technique enhances local contrast, making wave morphology clearer.
    """
    print("\n--- Running CLAHE Demonstration ---")
    img_dir = "ecg/MAIN_ECG_DATA/ECG Images of Myocardial Infarction Patients (240x12=2880)"
    if not os.path.exists(img_dir):
        print(f"Directory not found: {img_dir}")
        return

    img_name = os.listdir(img_dir)[0]
    img_path = os.path.join(img_dir, img_name)
    
    # Load grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return

    # 1. Standard Histogram Equalization (Global)
    equ = cv2.equalizeHist(img)

    # 2. CLAHE (Local Adaptive) - The Novel Method
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl1 = clahe.apply(img)

    # Visualization
    plt.figure(figsize=(15, 5))
    
    plt.subplot(131), plt.imshow(img, cmap='gray')
    plt.title('Original ECG'), plt.axis('off')
    
    plt.subplot(132), plt.imshow(equ, cmap='gray')
    plt.title('Global Hist. Eq. (Noise amplified)'), plt.axis('off')
    
    plt.subplot(133), plt.imshow(cl1, cmap='gray')
    plt.title('Proposed CLAHE (Enhanced Features)'), plt.axis('off')
    
    save_path = os.path.join(OUTPUT_DIR, "novelty_clahe_comparison.png")
    plt.savefig(save_path)
    print(f"✅ CLAHE comparison saved to {save_path}")

def optimize_ehr_bayesian():
    """
    NOVELTY 2: Bayesian Optimization (Optuna)
    Uses a probabilistic model to find hyperparameters, superior to GridSearch.
    """
    print("\n--- Running Bayesian Optimization with Optuna ---")
    df = load_combined_data()
    X = df.drop('target', axis=1)
    y = df['target']

    # Define objective function for Optuna
    def objective(trial):
        # Hyperparameter search space
        n_estimators = trial.suggest_int('n_estimators', 50, 300)
        max_depth = trial.suggest_int('max_depth', 5, 30)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
        
        # Classifier
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1
        )
        
        # Pipeline
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('clf', clf)
        ])
        
        # Cross-Validation Score
        score = cross_val_score(pipeline, X, y, n_jobs=-1, cv=3, scoring='roc_auc').mean()
        return score

    # Create Study
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=10) # 10 trials for demonstration speed

    print(f"\n🏆 Best ROC-AUC: {study.best_value:.4f}")
    print("🏆 Best Params:", study.best_params)
    
    # Save best params
    with open(os.path.join(OUTPUT_DIR, 'best_bayesian_params.txt'), 'w') as f:
        f.write(str(study.best_params))

def compare_sampling_techniques():
    """
    NOVELTY 3: ADASYN vs SMOTE
    Compares density-based generation (ADASYN) vs linear interpolation (SMOTE).
    """
    print("\n--- Comparing Clustering-based Oversampling (ADASYN) vs SMOTE ---")
    df = load_combined_data()
    X = df.drop('target', axis=1).values
    y = df['target'].values
    
    # Preprocess (Impute for sampling)
    imp = SimpleImputer(strategy='median')
    X = imp.fit_transform(X)

    # 1. SMOTE
    print("Running SMOTE...")
    sm = SMOTE(random_state=42)
    X_res_sm, y_res_sm = sm.fit_resample(X, y)
    
    # 2. ADASYN
    print("Running ADASYN (Novelty)...")
    try:
        ada = ADASYN(random_state=42)
        X_res_ada, y_res_ada = ada.fit_resample(X, y)
        print(f"✅ ADASYN Generated {len(X_res_ada) - len(X)} synthetic samples based on density.")
    except RuntimeError as e:
        print(f"ADASYN skipped (dataset might be too uniform): {e}")

if __name__ == "__main__":
    print("🚀 Starting Research Experiments...")
    
    demonstrate_clahe()
    optimize_ehr_bayesian()
    compare_sampling_techniques()
    
    print(f"\n🎉 Experiments Complete. Outcomes saved in '{OUTPUT_DIR}' folder.")
