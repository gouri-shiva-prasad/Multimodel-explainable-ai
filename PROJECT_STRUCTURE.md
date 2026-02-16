# 📂 CardioGuard AI - Project Structure

**Last Updated:** February 16, 2026  
**Status:** ✅ Cleaned & Organized

---

## 🌳 Directory Tree

```
cardio-vascular-disease-main/
│
├── 📁 data/                              # ✅ NEW: Centralized datasets
│   ├── Heart_disease_cleveland_new.csv   # UCI Cleveland dataset (303 records)
│   ├── cardio_train.csv                  # Primary training data (70k records)
│   ├── framingham.csv                    # Framingham Heart Study (4.2k records)
│   └── README.md                         # Dataset documentation
│
├── 📁 models/                            # Trained model files
│   ├── best_ehr_transformer.h5           # Advanced EHR Transformer (72.6% acc)
│   ├── ecg_efficientnet.h5               # EfficientNetB0 for ECG (65% acc)
│   ├── best_ehr_cnn.h5                   # Baseline 1D CNN
│   ├── ecg_model.h5                      # Baseline 2D CNN
│   ├── best_ehr_model.pkl                # Legacy model
│   ├── ehr_scaler_advanced.pkl           # RobustScaler for preprocessing
│   ├── ehr_imputer_advanced.pkl          # SimpleImputer for missing values
│   ├── ehr_scaler.pkl                    # Baseline scaler
│   ├── ehr_imputer.pkl                   # Baseline imputer
│   └── ehr_feature_names.pkl             # Feature name mapping
│
├── 📁 src/                               # Source code modules
│   ├── 📁 ehr/                           # EHR-specific modules
│   │   ├── __init__.py
│   │   ├── data.py                       # Data loading utilities
│   │   ├── evaluate.py                   # Evaluation metrics
│   │   ├── main.py                       # Main EHR pipeline
│   │   ├── models.py                     # Model definitions
│   │   ├── optimize.py                   # Hyperparameter optimization
│   │   ├── preprocessing.py              # Data preprocessing
│   │   └── sampling.py                   # SMOTE-Tomek sampling
│   │
│   ├── __init__.py
│   ├── explainability.py                 # Grad-CAM & SHAP (FIXED)
│   ├── fusion_model.py                   # Cross-modal attention fusion
│   ├── models_advanced.py                # Advanced architectures
│   ├── multimodal_predictor.py           # Baseline predictor
│   └── multimodal_predictor_advanced.py  # Advanced predictor
│
├── 📁 ecg/                               # ECG-specific code
│   ├── 📁 MAIN_ECG_DATA/                 # ECG image dataset (11k images)
│   │   ├── Myocardial Infarction/
│   │   ├── History of MI/
│   │   ├── Abnormal Heartbeat/
│   │   └── Normal/
│   └── train.py                          # ECG training script
│
├── 📁 scripts/                           # ✅ CLEANED: Utility scripts
│   ├── train_ultimate.py                 # Most advanced training pipeline
│   ├── evaluate_system.py                # System evaluation
│   ├── research_upgrades.py              # Research demonstrations
│   ├── debug_gradcam.py                  # Grad-CAM debugging
│   └── generate_diagram.py               # Architecture visualization
│
├── 📁 web/                               # Web interfaces
│   ├── app_advanced.py                   # Advanced UI (Transformer + EfficientNet)
│   └── app_ui.py                         # Baseline UI (1D CNN + 2D CNN)
│
├── 📁 docs/                              # ✅ CLEANED: Documentation
│   ├── PROJECT_REPORT.md                 # Comprehensive technical report
│   └── DEVELOPMENT_NOTES.md              # ✅ NEW: Consolidated dev history
│
├── 📁 research_results/                  # Research outputs
│   ├── best_bayesian_params.txt          # Optimized hyperparameters
│   └── novelty_clahe_comparison.png      # CLAHE enhancement comparison
│
├── 📄 README.md                          # Main project documentation
├── 📄 requirements.txt                   # Python dependencies
├── 📄 diagnose.py                        # CLI diagnostic tool
├── 📄 test_system.py                     # System validation script
└── 📄 .gitignore                         # Git ignore rules

```

---

## 📊 Summary Statistics

### Files Organized
- **Total Directories:** 8
- **Total Files:** 40+
- **Datasets:** 3 CSV files (~74k patient records)
- **Models:** 10 trained models
- **Scripts:** 5 utility scripts
- **Documentation:** 4 comprehensive docs

### Cleanup Actions Performed ✅
1. ✅ Created `data/` folder and moved all CSV files
2. ✅ Removed all `__pycache__` directories (3 locations)
3. ✅ Removed redundant training scripts (4 files)
4. ✅ Consolidated 4 summary docs into 1 comprehensive file
5. ✅ Added README to data folder
6. ✅ Verified .gitignore coverage

---

## 🎯 Key Directories Explained

### `/data` - Datasets
All training and validation datasets centralized here. Includes comprehensive README with dataset descriptions, statistics, and citations.

### `/models` - Trained Models
Contains all trained model files (.h5, .pkl) and preprocessing artifacts. Models are versioned (baseline vs advanced).

### `/src` - Core Logic
Modular source code organized by functionality:
- `ehr/` - EHR-specific processing
- Main modules for models, prediction, fusion, and explainability

### `/scripts` - Utilities
Training, evaluation, and research scripts. Kept only the most advanced and useful scripts.

### `/web` - User Interfaces
Streamlit-based web applications for interactive predictions and visualizations.

### `/docs` - Documentation
Comprehensive technical and development documentation. All historical notes consolidated into `DEVELOPMENT_NOTES.md`.

### `/ecg` - ECG Data & Code
ECG image dataset and training scripts isolated for clarity.

---

## 🚀 Quick Navigation

### To Train Models
```bash
cd scripts/
python train_ultimate.py
```

### To Run Web App
```bash
streamlit run web/app_advanced.py
```

### To View Datasets
```bash
cd data/
# See README.md for dataset details
```

### To Read Documentation
```bash
cd docs/
# PROJECT_REPORT.md - Technical details
# DEVELOPMENT_NOTES.md - Development history
```

---

## 📝 File Naming Conventions

- **`*_advanced.py`** - Advanced implementations (Transformer, EfficientNet)
- **`*.py`** (no suffix) - Baseline implementations
- **`best_*.h5`** - Best performing models
- **`*_scaler.pkl`** - Preprocessing scalers
- **`*_imputer.pkl`** - Missing value imputers

---

## ✨ Benefits of New Structure

1. **Clear Organization** - Datasets, models, code, and docs clearly separated
2. **No Clutter** - Removed cache files and redundant scripts
3. **Easy Navigation** - Logical folder hierarchy
4. **Comprehensive Docs** - All information consolidated and accessible
5. **Production Ready** - Clean structure suitable for deployment

---

**Maintained by:** CardioGuard AI Team  
**Version:** 3.2.0 (Cleaned & Organized)
