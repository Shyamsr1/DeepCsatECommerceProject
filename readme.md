# DeepCSAT E-Commerce Customer Satisfaction Prediction

## Project Overview
DeepCSAT is a **Deep Learning based Customer Satisfaction (CSAT) prediction system** designed for e-commerce customer support interactions. The system predicts **customer satisfaction scores from 1 to 5** using operational data, categorical service attributes, time features, and customer remarks.

The project demonstrates a **complete end-to-end machine learning pipeline**, including data preprocessing, feature engineering, model training, prediction generation, evaluation, and automated report generation.

This solution helps businesses **anticipate customer satisfaction outcomes and identify potential low-CSAT interactions early**, enabling faster customer recovery actions and improved service quality.

---

# Business Problem
Customer support teams in e-commerce platforms handle thousands of interactions daily. However, organizations often only learn about dissatisfaction **after the customer submits a CSAT survey**.

This creates a challenge:

- Dissatisfied customers may churn before corrective action can be taken.
- Service teams lack tools to identify risky interactions immediately.
- Operational patterns affecting customer satisfaction remain hidden.

This project aims to build a **predictive system capable of estimating CSAT scores from 1 to 5 based on customer support interaction data**, allowing businesses to proactively improve service quality.

---

# Project Objectives

- Predict **customer satisfaction score (1–5)** using deep learning
- Process **textual customer remarks and structured support data**
- Identify **high-risk interactions with potential low CSAT**
- Build a **reusable ML pipeline for prediction and evaluation**
- Generate **automated analytical reports for business insights**

---

# Dataset Description

The dataset contains **e-commerce customer support interaction data** including:

| Feature Type | Description |
|--------------|-------------|
| Customer remarks | Text feedback provided by customers |
| Product category | Category of the purchased product |
| Issue category | Type of customer complaint |
| Support channel | Chat, email, phone etc |
| Agent information | Service agent metadata |
| Time features | Order time, issue response time etc |
| Operational metrics | Handling time, service duration |
| CSAT Score | Target variable (1 to 5) |

---

# Project Architecture

```
DeepCsaTEcommerceProject
│
├── artifacts/
│   ├── best_model.keras
│   ├── model_saved.keras
│   ├── feature_info.json
│   ├── classification_report.json
│   ├── confusion_matrix.json
│   └── train_history.json
│
├── data/
│   └── eCommerce_Customer_support_data.csv
│
├── outputs/
│   ├── eda/
│   └── final_submission/
│
├── app.py
├── config.py
├── data.py
├── eda_deepcsat.py
├── model.py
├── predict.py
├── reports.py
├── test.py
├── train.py
├── predictions.csv
├── test_results_v2.csv
└── requirements.txt
```

---

# Machine Learning Pipeline

The project pipeline includes:

### 1. Data Preprocessing
- Text cleaning
- Handling missing values
- Categorical normalization
- Datetime feature extraction
- Numeric feature engineering

### 2. Feature Engineering
- Customer remark embeddings
- Encoded categorical variables
- Time-based operational metrics

### 3. Deep Learning Model
The model uses a **multiclass classification architecture**:

- Dense neural network layers
- ReLU activation
- Dropout regularization
- Softmax output layer (5 classes)

Output classes:

```
CSAT Score = {1, 2, 3, 4, 5}
```

---

# Model Training

The training process includes:

- Stratified dataset split
- Class imbalance handling
- Early stopping
- Model checkpointing
- Training history tracking

The best performing model is saved as:

```
artifacts/best_model.keras
```

---

# Model Evaluation

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Per-class performance analysis

These metrics are stored in:

```
artifacts/classification_report.json
artifacts/confusion_matrix.json
```

---

# Prediction Pipeline

The prediction pipeline:

1. Loads the trained model
2. Applies the same preprocessing pipeline
3. Generates probability predictions
4. Decodes CSAT class predictions
5. Stores results in:

```
predictions.csv
```

---

# Automated Reporting

The system automatically generates a **project evaluation report** including:

- Dataset statistics
- Model configuration
- Training results
- Classification report
- Confusion matrix
- Business insights
- Client recommendations
- Project conclusions

Generated report:

```
outputs/final_submission/project_submission_report.pdf
```

---

# Key Business Insights

- Customer satisfaction prediction is influenced by both **service context and textual feedback**.
- High-CSAT interactions are easier for the model to detect than mid-range satisfaction levels.
- Operational metrics such as **handling time and issue response time** influence customer perception.
- Predictive systems can help support teams **identify dissatisfied customers before survey feedback arrives**.

---

# Client Recommendations

- Integrate the model into **post-interaction monitoring systems**
- Flag **potential low-CSAT interactions for early intervention**
- Monitor prediction distributions to detect **data drift**
- Improve future models with **better feature engineering and class balancing**

---

# Five Key Conclusions

1. The project successfully implements a **multiclass CSAT prediction system for scores 1–5**.
2. The system demonstrates that **customer interaction data contains meaningful signals for predicting satisfaction levels**.
3. The pipeline provides a **complete machine learning workflow from training to automated reporting**.
4. The deployed model **best_model.keras serves as the primary production model**.
5. The project provides a **scalable foundation for operational customer satisfaction analytics**.

---

# Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/DeepCsaTEcommerceProject.git
cd DeepCsaTEcommerceProject
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Project Execution Order

Run the project in the following order:

### Step 1 — Exploratory Data Analysis
```
python eda_deepcsat.py
```

### Step 2 — Train the Model
```
python train.py
```

### Step 3 — Run Predictions
```
python predict.py
```

### Step 4 — Evaluate on Test Data
```
python test.py
```

### Step 5 — Generate Project Report
```
python reports.py
```

### Step 6 — Launch Interactive Application
```
streamlit run app.py
```

---

# Technologies Used

- Python
- TensorFlow / Keras
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- ReportLab

---

# Future Improvements

- Address class imbalance using advanced techniques
- Improve text feature extraction using transformer models
- Reduce noisy identity-based features
- Improve mid-range CSAT class prediction performance
- Deploy the system as a real-time microservice

---

# Author

Shyam SR  
Data Scientist | AI/ML Engineer | NLP Practitioner  

---

# License

This project is licensed under the **MIT License**.

```text
MIT License
Copyright (c) 2026

```

---

# Final Note

DeepCSAT demonstrates how deep learning can be applied to **predict customer satisfaction and support operational decision-making in e-commerce customer service environments**.