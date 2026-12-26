# Week 4 – Customer Churn Prediction

## Project Overview

This project focuses on predicting customer churn using machine learning techniques. The IBM Telco Customer Churn dataset is used to analyze customer information and build classification models that identify customers who are likely to leave a service.

## Dataset

**Dataset:** IBM Telco Customer Churn Dataset

- Original dataset: `data/Telco-Customer-Churn.csv`
- Cleaned dataset: `data/Telco-Customer-Churn-Cleaned.csv`
- Total records: 7,043
- Total columns: 21
- Target variable: `Churn`

Data preprocessing included handling missing values, converting data types, and preparing numerical and categorical features.

## Activities Completed

### Activity 1 – Predictive Model

- Loaded and explored the dataset.
- Performed data cleaning and exploratory data analysis.
- Identified numerical and categorical features.
- Applied preprocessing using Scikit-learn.
- Built Logistic Regression classification models.
- Compared baseline and balanced models.

### Activity 2 – Cross-Validation and Hyperparameter Tuning

- Applied Stratified 5-Fold Cross-Validation.
- Evaluated model performance using multiple metrics.
- Used GridSearchCV for hyperparameter tuning.
- Compared baseline, balanced, and tuned models.
- Selected the best configuration using F1-score.

Best parameters:
- C: 0.1
- Class weight: balanced

### Activity 3 – ML Pipeline and Joblib

- Built numerical and categorical preprocessing pipelines.
- Combined preprocessing using ColumnTransformer.
- Created a complete Scikit-learn Pipeline.
- Trained the tuned Logistic Regression model.
- Saved the complete pipeline using Joblib.
- Loaded the saved model and verified its predictions.

## Final Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 74.17% |
| Precision | 50.87% |
| Recall | 78.61% |
| F1-Score | 61.76% |
| ROC-AUC | 0.8410 |

## Project Structure

```text
Week4_Customer_Churn_Prediction/
│
├── Activity1_Predictive_Model/
│   └── Customer_Churn_Prediction.ipynb
│
├── Activity2_Cross_Validation_Tuning/
│   └── Customer_Churn_Cross_Validation_Tuning.ipynb
│
├── Activity3_ML_Pipeline_Joblib/
│   └── Customer_Churn_ML_Pipeline_Joblib.ipynb
│
├── data/
│   ├── Telco-Customer-Churn.csv
│   └── Telco-Customer-Churn-Cleaned.csv
│
├── models/
│   └── customer_churn_pipeline.joblib
│
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Conclusion

This project demonstrates an end-to-end machine learning workflow, from data preparation and exploratory analysis to model evaluation, hyperparameter tuning, pipeline creation, and model serialization.

The trained pipeline was successfully saved and loaded using Joblib. The loaded model produced identical predictions to the original trained pipeline on all 1,409 test samples.