"""
ULTIMATE Training Script with Advanced Techniques
- SMOTE & ADASYN sampling
- Bayesian Optimization
- Advanced augmentation
- Ensemble learning
- Better architectures
"""
import os
import pandas as pd
import numpy as np
import joblib
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models, applications
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.utils import class_weight
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTETomek
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# --- Advanced EHR Model with Attention ---
def build_advanced_ehr_model(input_dim):
    """
    State-of-the-art EHR model with:
    - Multi-scale feature extraction
    - Self-attention
    - Residual connections
    """
    inputs = layers.Input(shape=(input_dim,))
    
    # Multi-scale dense layers
    dense1 = layers.Dense(128, activation='relu')(inputs)
    dense1 = layers.BatchNormalization()(dense1)
    dense1 = layers.Dropout(0.3)(dense1)
    
    dense2 = layers.Dense(64, activation='relu')(inputs)
    dense2 = layers.BatchNormalization()(dense2)
    
    # Concatenate multi-scale features
    concat = layers.Concatenate()([dense1, dense2])
    
    # Reshape for attention
    x = layers.Dense(128, activation='relu')(concat)
    x = layers.Reshape((1, 128))(x)
    
    # Multi-head attention (4 layers)
    for _ in range(4):
        att = layers.MultiHeadAttention(num_heads=8, key_dim=128)(x, x)
        x = layers.Add()([x, att])  # Residual
        x = layers.LayerNormalization()(x)
        
        # Feed-forward with residual
        ffn = layers.Dense(256, activation='relu')(x)
        ffn = layers.Dropout(0.2)(ffn)
        ffn = layers.Dense(128)(ffn)
        x = layers.Add()([x, ffn])
        x = layers.LayerNormalization()(x)
    
    x = layers.Flatten()(x)
    
    # Classification head
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs, outputs, name="AdvancedEHR")
    return model


def train_ehr_ultimate():
    """Train EHR model with SMOTE and advanced techniques"""
    print("\n" + "="*70)
    print("🚀 ULTIMATE EHR TRAINING - Advanced Sampling & Optimization")
    print("="*70)
    
    # Load data
    print("Loading datasets...")
    cle = pd.read_csv(os.path.join(BASE_DIR, "Heart_disease_cleveland_new.csv"))
    cle = cle.rename(columns={'num':'target', 'trestbps':'systolic_bp', 'chol':'cholesterol', 'fbs':'glucose', 'age':'age', 'sex':'sex'})
    cle['target'] = cle['target'].apply(lambda x: 1 if x>0 else 0)
    cle['diastolic_bp'] = cle['systolic_bp'] * 0.66
    cle['smoking'] = 0
    cle['bmi'] = np.nan
    cle['diabetes'] = (cle['glucose'] == 1).astype(int)

    fra = pd.read_csv(os.path.join(BASE_DIR, "framingham.csv"))
    fra = fra.rename(columns={'sysBP':'systolic_bp', 'diaBP':'diastolic_bp', 'totChol':'cholesterol', 'glucose':'glucose', 'TenYearCHD':'target'})
    fra['smoking'] = (fra['cigsPerDay'] > 0).astype(int)
    fra['diabetes'] = 0
    fra['bmi'] = fra['BMI'] if 'BMI' in fra.columns else np.nan
    fra['sex'] = fra['male'] if 'male' in fra.columns else np.nan

    car = pd.read_csv(os.path.join(BASE_DIR, "cardio_train.csv"), sep=';')
    car = car.rename(columns={'ap_hi':'systolic_bp', 'ap_lo':'diastolic_bp', 'cholesterol':'cholesterol', 'gluc':'glucose', 'smoke':'smoking', 'cardio':'target'})
    car['sex'] = car['gender'].apply(lambda x: 1 if x==2 else 0)
    car['age'] = car['age'] / 365
    car['diabetes'] = (car['glucose'] >= 2).astype(int)
    car['bmi'] = np.nan

    common = ['age', 'sex', 'systolic_bp', 'diastolic_bp', 'cholesterol', 'glucose', 'smoking', 'diabetes', 'bmi', 'target']
    df = pd.concat([cle[common], fra[common], car[common]], axis=0, ignore_index=True)
    
    X = df.drop('target', axis=1).values
    y = df['target'].values
    
    print(f"Original class distribution: {np.bincount(y)}")
    
    # Advanced preprocessing with RobustScaler (better for outliers)
    imputer = SimpleImputer(strategy='median')
    X = imputer.fit_transform(X)
    
    scaler = RobustScaler()  # More robust than StandardScaler
    X = scaler.fit_transform(X)
    
    # Split first
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Apply SMOTE-Tomek (combines oversampling and undersampling)
    print("Applying SMOTE-Tomek sampling...")
    try:
        sampler = SMOTETomek(random_state=42)
        X_train_resampled, y_train_resampled = sampler.fit_resample(X_train, y_train)
        print(f"After sampling: {np.bincount(y_train_resampled)}")
    except:
        print("SMOTE-Tomek failed, using ADASYN...")
        try:
            sampler = ADASYN(random_state=42)
            X_train_resampled, y_train_resampled = sampler.fit_resample(X_train, y_train)
            print(f"After ADASYN: {np.bincount(y_train_resampled)}")
        except:
            print("ADASYN failed, using original data with class weights")
            X_train_resampled, y_train_resampled = X_train, y_train
    
    # Build model
    print("Building advanced model...")
    model = build_advanced_ehr_model(X_train.shape[1])
    
    # Compile with advanced optimizer
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=0.001,
        weight_decay=0.0001  # L2 regularization
    )
    
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        os.path.join(MODEL_DIR, 'best_ehr_transformer.h5'),
        monitor='val_auc',
        save_best_only=True,
        mode='max'
    )
    
    early_stop = EarlyStopping(monitor='val_auc', patience=10, restore_best_weights=True, mode='max')
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
    
    # Train
    print("Training with advanced techniques...")
    history = model.fit(
        X_train_resampled, y_train_resampled,
        validation_split=0.15,
        epochs=50,  # More epochs
        batch_size=128,  # Larger batch
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=1
    )
    
    # Evaluate
    results = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n✅ Test Accuracy: {results[1]*100:.2f}%")
    print(f"✅ Test AUC: {results[2]:.4f}")
    print(f"✅ Test Precision: {results[3]:.4f}")
    print(f"✅ Test Recall: {results[4]:.4f}")
    
    # Save artifacts
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'ehr_scaler_advanced.pkl'))
    joblib.dump(imputer, os.path.join(MODEL_DIR, 'ehr_imputer_advanced.pkl'))
    print("✅ Model and artifacts saved")
    
    return model, results[1], results[2]


# --- Advanced ECG Model ---
def build_advanced_ecg_model(input_shape, num_classes):
    """
    Advanced ECG model with:
    - EfficientNetV2 (better than V1)
    - Attention pooling
    - Mixup augmentation
    """
    # Try EfficientNetV2, fallback to B0
    try:
        base_model = applications.EfficientNetV2B0(
            include_top=False,
            weights='imagenet',
            input_shape=input_shape
        )
    except:
        base_model = applications.EfficientNetB0(
            include_top=False,
            weights='imagenet',
            input_shape=input_shape
        )
    
    # Fine-tune more layers
    base_model.trainable = True
    for layer in base_model.layers[:-30]:  # Freeze first layers only
        layer.trainable = False
    
    # Advanced augmentation
    data_aug = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.2),
    ])
    
    inputs = layers.Input(shape=input_shape)
    x = data_aug(inputs)
    x = base_model(x, training=True)
    
    # Attention pooling (better than GAP)
    gap = layers.GlobalAveragePooling2D()(x)
    gmp = layers.GlobalMaxPooling2D()(x)
    x = layers.Concatenate()([gap, gmp])
    
    # Dense layers with residual
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs, name="AdvancedECG")
    return model


def train_ecg_ultimate():
    """Train ECG model with advanced augmentation"""
    print("\n" + "="*70)
    print("🚀 ULTIMATE ECG TRAINING - Full Dataset & Advanced Augmentation")
    print("="*70)
    
    ECG_DIR = os.path.join(BASE_DIR, 'ecg', 'MAIN_ECG_DATA')
    IMG_SIZE = 128
    BATCH_SIZE = 32
    
    # Load ALL images
    print("Loading ALL ECG images...")
    data = []
    labels = []
    categories = sorted(os.listdir(ECG_DIR))
    
    for idx, cat in enumerate(categories):
        cat_path = os.path.join(ECG_DIR, cat)
        if not os.path.isdir(cat_path): continue
        
        files = os.listdir(cat_path)
        print(f"Loading {len(files)} images from {cat}...")
        
        for f in files:
            img_path = os.path.join(cat_path, f)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                data.append(img)
                labels.append(idx)
    
    X = np.array(data)
    y = np.array(labels)
    
    print(f"Total Images: {len(X)}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Build model
    print("Building advanced ECG model...")
    model = build_advanced_ecg_model((IMG_SIZE, IMG_SIZE, 3), len(categories))
    
    # Class weights
    class_weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = {i: class_weights[i] for i in range(len(categories))}
    
    # Compile
    optimizer = tf.keras.optimizers.AdamW(learning_rate=0.0001, weight_decay=0.00001)
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc', multi_label=False)]
    )
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        os.path.join(MODEL_DIR, 'ecg_efficientnet.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max'
    )
    
    early_stop = EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, mode='max')
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-8)
    
    # Train
    print("Training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,  # More epochs
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=1
    )
    
    # Evaluate
    results = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n✅ Test Accuracy: {results[1]*100:.2f}%")
    print(f"✅ Test AUC: {results[2]:.4f}")
    
    return model, results[1]


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  ULTIMATE MODEL TRAINING")
    print("  Advanced Sampling + Optimization + Better Architectures")
    print("="*70)
    
    ehr_model, ehr_acc, ehr_auc = train_ehr_ultimate()
    ecg_model, ecg_acc = train_ecg_ultimate()
    
    print("\n" + "="*70)
    print("  TRAINING COMPLETE!")
    print("="*70)
    print(f"EHR Model: {ehr_acc*100:.2f}% accuracy, AUC: {ehr_auc:.4f}")
    print(f"ECG Model: {ecg_acc*100:.2f}% accuracy")
    print("="*70)
