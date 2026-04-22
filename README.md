# 🩺 DiabetAI — Diabetes Risk Predictor

A machine learning web application that predicts diabetes risk using a **Random Forest** model trained on the Pima Indians Diabetes dataset.

## 📁 Project Structure
```
diabetes_app/
├── app.py                  ← Flask backend + ML model
├── templates/
│   └── index.html          ← Beautiful frontend UI
├── diabetes_sample.csv     ← Sample CSV for batch testing
├── requirements.txt        ← Python dependencies
└── README.md
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

## 🎯 Features

| Feature | Description |
|---|---|
| **Manual Input** | Enter 8 clinical values and get instant prediction |
| **CSV Upload** | Batch predict for multiple patients at once |
| **Risk Levels** | LOW / MODERATE / HIGH classification |
| **Probability Score** | Exact diabetes probability percentage |
| **Feature Importance** | Visual breakdown of what drives the prediction |

## 📊 Required CSV Columns

Your CSV must have these exact column names:
```
Pregnancies, Glucose, BloodPressure, SkinThickness, 
Insulin, BMI, DiabetesPedigreeFunction, Age
```

Optional: `Outcome` column (0 or 1) — ignored during prediction.

## 🧠 Model Details

- **Algorithm**: Random Forest (200 estimators)
- **Features**: 8 clinical parameters
- **Preprocessing**: StandardScaler, median imputation for zero values
- **Accuracy**: ~85% on held-out test set

## ⚠️ Disclaimer

This tool is for **educational purposes only** and is not a substitute for professional medical diagnosis.
