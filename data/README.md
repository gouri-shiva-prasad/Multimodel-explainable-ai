# 📊 CardioGuard AI - Dataset Information

This folder contains all datasets used for training and evaluating the CardioGuard AI system.

---

## 📁 Dataset Files

### 1. `cardio_train.csv`
- **Source:** Cardiovascular Disease dataset
- **Records:** 70,000 patient records
- **Features:** 12 clinical features
- **Target:** Binary (0 = No disease, 1 = Disease)
- **Size:** ~2.8 MB
- **Use:** Primary EHR training dataset

**Features:**
- Age, Gender, Height, Weight
- Systolic BP, Diastolic BP
- Cholesterol, Glucose
- Smoking, Alcohol intake
- Physical activity
- Cardiovascular disease (target)

---

### 2. `framingham.csv`
- **Source:** Framingham Heart Study
- **Records:** ~4,240 patient records
- **Features:** 16 clinical features
- **Target:** 10-year CHD risk
- **Size:** ~187 KB
- **Use:** Validation and supplementary training

**Features:**
- Demographics (age, sex, education)
- Medical history (diabetes, BP meds, stroke, hypertension)
- Clinical measurements (cigarettes/day, BP, cholesterol, BMI, heart rate, glucose)
- Target: TenYearCHD

---

### 3. `Heart_disease_cleveland_new.csv`
- **Source:** Cleveland Heart Disease Database (UCI)
- **Records:** 303 patient records
- **Features:** 14 clinical features
- **Target:** Multi-class (0-4 severity levels)
- **Size:** ~11 KB
- **Use:** Testing and validation

**Features:**
- Age, Sex, Chest pain type
- Resting BP, Cholesterol
- Fasting blood sugar, ECG results
- Max heart rate, Exercise angina
- ST depression, Slope, Vessels
- Thalassemia
- Target: Heart disease severity (0-4)

---

## 🔍 Dataset Statistics

| Dataset | Records | Features | Classes | Size |
|---------|---------|----------|---------|------|
| cardio_train.csv | 70,000 | 12 | 2 | 2.8 MB |
| framingham.csv | 4,240 | 16 | 2 | 187 KB |
| Heart_disease_cleveland_new.csv | 303 | 14 | 5 | 11 KB |

**Total Records:** ~74,543 patient records

---

## 📝 Usage in CardioGuard AI

### EHR Model Training
The Tabular Transformer model is primarily trained on `cardio_train.csv`:
```bash
python scripts/train_ultimate.py
```

### Data Preprocessing
All datasets undergo:
1. **Missing Value Imputation** - SimpleImputer with median strategy
2. **Feature Scaling** - RobustScaler for outlier resistance
3. **Class Balancing** - SMOTE-Tomek for balanced training
4. **Train-Test Split** - 80/20 stratified split

---

## ⚠️ Important Notes

### Data Privacy
- All datasets are publicly available research datasets
- No personally identifiable information (PII) included
- Datasets are anonymized and de-identified

### Medical Disclaimer
- These datasets are for **research and educational purposes only**
- NOT intended for clinical diagnosis or treatment decisions
- Always consult healthcare professionals for medical advice

### Data Quality
- Some datasets may have missing values (handled by preprocessing)
- Feature distributions may vary across datasets
- Cross-validation recommended for robust evaluation

---

## 📚 Dataset Sources & Citations

### Cardiovascular Disease Dataset
- **Source:** Kaggle
- **URL:** https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
- **License:** Public Domain

### Framingham Heart Study
- **Source:** Kaggle/NHLBI
- **URL:** https://www.kaggle.com/datasets/amanajmera1/framingham-heart-study-dataset
- **License:** Public Domain

### Cleveland Heart Disease Database
- **Source:** UCI Machine Learning Repository
- **URL:** https://archive.ics.uci.edu/ml/datasets/heart+disease
- **Citation:** Detrano, R., et al. (1989)
- **License:** Public Domain

---

## 🔄 Adding New Datasets

To add your own dataset:

1. Place CSV file in this `data/` folder
2. Ensure it has appropriate clinical features
3. Update preprocessing in `src/ehr/preprocessing.py`
4. Retrain models:
   ```bash
   python scripts/train_ultimate.py --data data/your_dataset.csv
   ```

---

**Last Updated:** February 16, 2026  
**Maintained by:** CardioGuard AI Team
