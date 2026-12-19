# 📊 Telco Customer Churn Prediction

An end-to-end Machine Learning project that analyzes customer behavior and predicts customer churn using Python, Scikit-learn, and XGBoost, with an interactive Streamlit dashboard.

## 🚀 Project Overview

Customer churn is a major challenge for telecommunications companies. Understanding why customers leave can help businesses improve customer retention and make better decisions.

This project uses historical customer data to identify churn patterns, analyze important factors influencing customer decisions, and build machine learning models to predict whether a customer is likely to leave.

## 🎯 Project Objectives

- Perform Exploratory Data Analysis (EDA) to understand customer behavior.
- Clean and preprocess customer data.
- Identify key factors associated with customer churn.
- Build and compare multiple Machine Learning models.
- Evaluate model performance using appropriate classification metrics.
- Develop an interactive dashboard for customer churn prediction.

## 📂 Dataset

**Dataset:** Telco Customer Churn

**File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

- Total records: 7,043 customers
- Total features: 21 columns
- Target variable: `Churn`
- Classification type: Binary Classification

The target variable contains two classes:
- `Yes`: Customer churned.
- `No`: Customer did not churn.

## 🔍 Exploratory Data Analysis (EDA)

EDA was performed to understand customer characteristics and identify patterns associated with churn.

Key findings:

- Customers with month-to-month contracts have higher churn rates.
- Customers with shorter tenure are more likely to leave.
- Customers with higher monthly charges show greater churn tendencies.
- Fiber optic internet customers represent an important segment for churn analysis.
- Customers without technical support tend to have higher churn rates.

## ⚙️ Data Preprocessing

The following preprocessing techniques were applied:

- Handling missing and inconsistent values.
- Encoding categorical variables.
- Feature engineering.
- Feature scaling using StandardScaler.
- Train-test split with stratification.
- Preparing numerical and categorical features for model training.

## 🤖 Machine Learning Models

Three classification algorithms were trained and evaluated:

1. Logistic Regression
2. Random Forest Classifier
3. XGBoost Classifier

### Model Evaluation

The models were evaluated on the test dataset using:

- Accuracy
- Precision
- Recall
- F1-score

### Test Set Performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 0.66 | 0.56 | 0.60 |
| Random Forest | 76.37% | 0.55 | 0.62 | 0.58 |
| XGBoost | 80.48% | 0.67 | 0.53 | 0.59 |

### Cross-Validation Results

| Model | Accuracy | F1-score |
|---|---:|---:|
| Logistic Regression | 0.802 | 0.592 |
| Random Forest | 0.776 | 0.604 |
| XGBoost | 0.805 | 0.590 |

**Model Selection:** Random Forest was retained as the final candidate in the project notebook, with the highest cross-validation F1-score. Logistic Regression achieved the highest test-set F1-score among the reported models.

## 📈 Streamlit Dashboard

The project includes an interactive Streamlit application called **ChurnIQ**.

Dashboard pages:

- **Executive Overview:** customer and churn KPIs, customer-status distribution, contract and tenure churn rates, and monthly charges at risk.
- **Customer Segmentation:** churn-rate comparisons across contract, tenure, demographics, partner/dependent status, internet service, and payment method; includes the customer explorer and export.
- **Churn Drivers & Service Analysis:** add-on services, payment, contract, monthly-charge quartiles, customer bill distributions, contract/service heatmap, and aggregated model feature importance.
- **Revenue & Retention Insights:** filter-aware recurring-charge estimates, churn-related revenue exposure by segment, and data-derived retention opportunities.
- **Churn Prediction:** an explicit-submit customer form using the existing trained preprocessing and prediction pipeline.

Contract, service, demographic, tenure, and monthly-charge filters update the four analytics pages. They do not affect individual model predictions.

The dataset is a customer snapshot without a date field, so the dashboard does not present historical churn trends. Monthly revenue at risk is calculated as the sum of monthly charges for customers marked as churned; it is a snapshot exposure estimate, not realized future revenue or a forecast. Segment findings describe associations, not causes.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Model Serialization | Joblib |
| Dashboard | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
project-1/
│
├── .gitignore
├── README.md
├── Customer_Churn.ipynb
│
└── elco_Churn_Project/
    ├── app.py
    ├── churn_pipeline.joblib
    └── WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## 💻 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Chheangdaravichea/Telco-Customer-Churn-Prediction.git
```

### 2. Navigate to the project folder

```bash
cd Telco-Customer-Churn-Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
cd elco_Churn_Project
streamlit run app.py
```

The application will open in your browser.

## 👨‍💻 Author

**Chheang Daravichea**

Computer Science Student 

GitHub: [@Chheangdaravichea](https://github.com/Chheangdaravichea)

---

⭐ If you find this project interesting, feel free to explore the repository!
