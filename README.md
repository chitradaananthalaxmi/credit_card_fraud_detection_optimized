# FRAUD.NET — Credit Card Fraud Detection System

An advanced AI-powered credit card fraud detection dashboard built using Machine Learning, Streamlit, and XGBoost.

## Live Demo
[Open Streamlit App](https://credit-card-fraud-detection-optimized-4444.streamlit.app/)

## GitHub Repository
[Project Repository](https://github.com/chitradaananthalaxmi/credit_card_fraud_detection_optimized/edit/main)

---

# Features

- Multi-model fraud detection system
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- SMOTE oversampling for imbalance handling
- ROC Curve visualization
- Confusion Matrix analysis
- Feature Importance intelligence
- AI-powered model summary
- Real-time fraud scan simulator
- Interactive futuristic cyberpunk UI
- Downloadable reports and CSV summaries

---

# Tech Stack

- Python
- Streamlit
- Scikit-learn
- XGBoost
- Pandas
- NumPy
- Plotly
- Matplotlib
- Imbalanced-learn

---

# Dataset

Dataset used:
Credit Card Fraud Detection Dataset

- Total Transactions: 284,807
- Fraud Cases: 492
- Highly imbalanced dataset

---

# Machine Learning Workflow

1. Data preprocessing
2. Train-test split
3. SMOTE oversampling
4. Model training
5. Evaluation using:
   - Precision
   - Recall
   - F1-score
   - ROC-AUC
6. Live transaction prediction
7. Feature importance analysis

---

# Model Performance

| Model | ROC-AUC |
|------|------|
| Logistic Regression | 0.944 |
| Decision Tree | 0.940 |
| Random Forest | 0.985 |
| XGBoost | 0.982 |

Best overall model: Random Forest


---

# How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
