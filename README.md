# 🫀 CardioGuard AI - Advanced Multimodal CVD Prediction System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.13+](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## 🌟 Overview

CardioGuard AI is a state-of-the-art **Explainable Multimodal AI System** for cardiovascular disease prediction that combines:
- **Tabular Clinical Data (EHR)** - Patient vitals and medical history
- **12-Lead ECG Images** - Cardiac electrical activity visualization

### Key Innovations
✨ **Advanced Architectures**
- **Tabular Transformer** for EHR data (self-attention mechanism)
- **EfficientNetB0** for ECG images (transfer learning from ImageNet)
- **Cross-Modal Attention Fusion** (optional) for intelligent multimodal integration

🔍 **Explainable AI (XAI)**
- **Grad-CAM** - Visual heatmaps showing which ECG regions triggered alerts
- **SHAP** - Quantitative analysis of clinical factor contributions

🎯 **Performance**
- ECG Model: ~65% accuracy (EfficientNet on limited training data)
- EHR Model: ~73% accuracy (Tabular Transformer)
- Combined System: Robust multimodal risk stratification

---

## 📁 Project Structure

```
cardio-vascular-disease-main/
├── docs/
│   └── PROJECT_REPORT.md          # Comprehensive documentation
├── ecg/
│   └── MAIN_ECG_DATA/              # ECG image dataset (~11k images)
├── models/                         # Trained model artifacts
│   ├── best_ehr_transformer.h5     # Advanced EHR model
│   ├── ecg_efficientnet.h5         # Advanced ECG model
│   ├── ehr_scaler_advanced.pkl     # Data preprocessing
│   └── ehr_imputer_advanced.pkl
├── scripts/                        # Training & evaluation
│   ├── train_advanced.py           # Train Transformer + EfficientNet
│   ├── evaluate_system.py          # Performance metrics
│   └── research_upgrades.py        # Novel techniques (CLAHE, Optuna)
├── src/                            # Core logic
│   ├── models_advanced.py          # Model architectures
│   ├── fusion_model.py             # Cross-modal attention
│   ├── multimodal_predictor_advanced.py  # Prediction engine
│   └── explainability.py           # XAI implementations
├── web/                            # User interfaces
│   ├── app_ui.py                   # Standard UI (1D CNN)
│   └── app_advanced.py             # Advanced UI (Transformer)
├── requirements.txt                # Dependencies
└── README.md                       # This file
```

---

## ⚠️ Important Note: Large Files

Due to GitHub's file size limits, the **trained model files (>50MB)** and **ECG dataset raw images** are excluded from this repository.

### 📥 1. Get the Data
- **ECG Images:** Download from [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) and extract to `ecg/MAIN_ECG_DATA/`
- **Clinical Data:** Included in `data/` folder

### 🧠 2. Get the Models
You have two options:
1. **Train Locally (Recommended):** Run `python scripts/train_ultimate.py` to generate all models (~15 mins)
2. **Download Pre-trained:** (Add link to Google Drive/Dropbox release if available)

The system will automatically detect if models are missing and prompt you to train them.

---


## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd cardio-vascular-disease-main

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Advanced Web Application

```bash
streamlit run web/app_advanced.py
```

The application will open in your browser at `http://localhost:8501`

### 3. Using the System

1. **Enter Patient Data** in the sidebar (Age, BP, Cholesterol, etc.)
2. **Upload ECG Image** (12-lead ECG in JPG/PNG format)
3. **Click "Analyze Risk Profile"**
4. **View Results:**
   - Overall risk score (Low/Moderate/High)
   - Individual EHR and ECG risk scores
   - Grad-CAM visual explanation
   - SHAP clinical factor analysis

---

## 🔬 Training Models

### Train Advanced Models (Transformer + EfficientNet)

```bash
python scripts/train_advanced.py
```

This will:
- Train Tabular Transformer on combined EHR datasets (Cleveland, Framingham, Cardio)
- Train EfficientNetB0 on ECG images
- Save models to `models/` directory
- Training time: ~10-15 minutes on CPU

### Evaluate System Performance

```bash
python scripts/evaluate_system.py
```

---

## 📊 Model Architectures

### 1. Tabular Transformer (EHR)
```python
Input (9 features) 
  → Dense Projection (32 dim)
  → Multi-Head Self-Attention (2 heads, 2 layers)
  → Layer Normalization + Feed Forward
  → Dense (32) → Dropout → Output (Sigmoid)
```

**Why Transformer?**
- Captures complex feature interactions (e.g., how Diabetes amplifies Smoking risk)
- Self-attention provides built-in interpretability

### 2. EfficientNetB0 (ECG)
```python
Input (128x128x3 RGB)
  → EfficientNetB0 Base (ImageNet pretrained)
  → Global Average Pooling
  → Batch Normalization → Dropout (0.3)
  → Dense (4 classes, Softmax)
```

**Why EfficientNet?**
- State-of-the-art accuracy with minimal parameters
- Transfer learning from ImageNet accelerates training
- Efficient for deployment

### 3. Cross-Modal Attention Fusion (Optional)
```python
EHR Features (32 dim) ────┐
                          ├─→ Multi-Head Attention → Risk Score
ECG Features (1280 dim) ──┘
```

**Why Cross-Modal Attention?**
- Learns context-dependent fusion rules
- Example: "If patient is young, prioritize ECG arrhythmia signals"

---

## 🧪 Datasets

### EHR Data (74,543 records)
- **Cleveland Heart Disease** (303 records)
- **Framingham Heart Study** (4,238 records)
- **Cardiovascular Disease Dataset** (70,000 records)

### ECG Images (11,148 images)
- Normal: 3,408 images
- Abnormal Heartbeat: 2,796 images
- Myocardial Infarction: 2,880 images
- History of MI: 2,064 images

---

## 🔍 Explainability Features

### Grad-CAM (Gradient-weighted Class Activation Mapping)
- Highlights ECG regions the CNN focused on
- Red areas = High importance (abnormalities)
- Blue areas = Low importance

### SHAP (SHapley Additive exPlanations)
- Shows how each clinical factor (Age, BP, etc.) contributed to the risk score
- Positive values = Increased risk
- Negative values = Decreased risk

---

## 📈 Performance Metrics

| Model | Accuracy | Notes |
|-------|----------|-------|
| EHR Transformer | 72.6% | On combined dataset |
| ECG EfficientNet | 65% | Limited training (1000 images/class) |
| Combined System | - | Robust multimodal fusion |

**Note:** ECG accuracy can be significantly improved by:
- Training on full dataset (11k images)
- Increasing epochs (currently 10)
- Fine-tuning more layers

---

## 🛠️ Advanced Features

### 1. Novel Preprocessing
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization) for ECG enhancement
- **ADASYN** (Adaptive Synthetic Sampling) for data balancing

### 2. Hyperparameter Optimization
- **Bayesian Optimization** using Optuna framework
- Achieved AUC 0.773 on EHR data

### 3. Modular Architecture
- Easy to swap models (e.g., replace Transformer with TabNet)
- Pluggable fusion strategies

---

## 🚧 Future Enhancements

1. **Vision Transformers (ViT)** for ECG analysis
2. **TabNet** for even better tabular data performance
3. **Federated Learning** for multi-hospital training
4. **Real-time Wearable Integration** (smartwatch data)
5. **LLM Integration** for natural language reports

---

## 📝 Citation

If you use this project in your research, please cite:

```bibtex
@software{cardioguard_ai_2026,
  title={CardioGuard AI: Explainable Multimodal CVD Prediction},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/cardioguard-ai}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## ⚠️ Disclaimer

This is a research/educational project. **NOT FOR CLINICAL USE** without proper validation and regulatory approval. Always consult healthcare professionals for medical decisions.

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

---

## 📧 Contact

For questions or collaborations, please open an issue on GitHub.

---

**Built with ❤️ using TensorFlow, Keras, and Streamlit**
