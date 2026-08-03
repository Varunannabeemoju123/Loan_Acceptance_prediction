**# 🏦 Loan Acceptance Prediction using XGBoost

A Machine Learning project that predicts whether a loan application will be **Approved** or **Rejected** based on applicant details. The model is built using the **XGBoost Classifier**, one of the most powerful gradient boosting algorithms for classification tasks.

---

## 📌 Project Overview

Financial institutions receive thousands of loan applications every day. Manually evaluating every application is time-consuming and prone to inconsistency.

This project automates the prediction process by training an XGBoost model on historical loan data to classify whether a loan should be approved.

---

## 🚀 Features

- Data preprocessing
- Label Encoding for categorical features
- Train-Test Split
- XGBoost Classifier
- Model Evaluation
- Confusion Matrix
- Classification Report
- Feature Importance Visualization

---

## 📂 Dataset Features

| Feature | Description |
|---------|-------------|
| loan_id | Unique Loan ID |
| no_of_dependents | Number of Dependents |
| education | Graduate / Not Graduate |
| self_employed | Yes / No |
| income_annum | Annual Income |
| loan_amount | Requested Loan Amount |
| loan_term | Loan Duration |
| cibil_score | Credit Score |
| residential_assets_value | Residential Asset Value |
| commercial_assets_value | Commercial Asset Value |
| luxury_assets_value | Luxury Asset Value |
| bank_asset_value | Bank Asset Value |
| loan_status | Target Variable |

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn

---

## 📊 Machine Learning Workflow

1. Load Dataset
2. Handle Categorical Data
3. Encode Features
4. Split Dataset
5. Train XGBoost Model
6. Evaluate Performance
7. Predict Loan Status

---

## 📈 Model Evaluation

The model is evaluated using:

- Accuracy Score
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

---

## 📁 Project Structure

```
Loan-Acceptance-Prediction/
│
├── dataset/
│   └── loan_approval_dataset.csv
│
├── model/
│   └── xgboost_model.pkl
│
├── notebook/
│   └── Loan_Prediction.ipynb
│
├── images/
│   └── feature_importance.png
│
├── requirements.txt
├── README.md
└── main.py
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/your-username/Loan-Acceptance-Prediction.git
```

Move into the project folder

```bash
cd Loan-Acceptance-Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python main.py
```

---

## 📷 Feature Importance

XGBoost provides feature importance scores that help identify which factors contribute most to loan approval.

Common important features include:

- CIBIL Score
- Annual Income
- Loan Amount
- Asset Values
- Loan Term

---

## 🎯 Future Improvements

- Hyperparameter Tuning
- Cross Validation
- Web Application using Flask/FastAPI
- Model Deployment
- SHAP Explainability
- Real-time Loan Prediction API

---

## 📚 Learning Outcomes

Through this project, I learned:

- Data preprocessing
- Feature encoding
- Handling real-world datasets
- Gradient Boosting
- XGBoost algorithm
- Classification metrics
- Feature importance analysis
- Model serialization using Joblib/Pickle

---

## 👨‍💻 Author

**Varun Annabeemoju**

B.Tech CSE (Data Science)

Machine Learning | Flutter Developer | Python

---

## ⭐ If you found this project useful, consider giving it a Star!**
