# 🫀 ECG Dataset

The ECG images used for training are located in this folder.

## 📂 Expected Structure

```
ecg/MAIN_ECG_DATA/
├── Myocardial Infarction/       # Class 0
├── History of MI/               # Class 1
├── Abnormal Heartbeat/          # Class 2
└── Normal/                      # Class 3
```

## 📥 How to Get the Data

Due to GitHub size limits, the raw ECG images are not included in the repository.

1. **Download the Dataset:**
   - Source: [ECG Images Dataset of Cardiac Patients (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
   - Or your custom dataset

2. **Place the Data:**
   - Extract the dataset into `ecg/MAIN_ECG_DATA/`
   - Ensure the folder names match the structure above

3. **Verify:**
   - The `train_ultimate.py` script will automatically load images from this directory

---

**Note:** The `.gitignore` file is configured to exclude `MAIN_ECG_DATA/` to keep the repository lightweight.
