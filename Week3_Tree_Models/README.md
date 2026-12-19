\# Week 3 – Task 2: Tree Models



\## 1. Introduction

This task implements Decision Tree and Random Forest classification models using the Titanic dataset to predict passenger survival.



\## 2. Dataset

\- Dataset: Titanic Training Dataset

\- Total records: 891

\- Target variable: Survived



\## 3. Tools and Libraries

\- Python

\- Pandas

\- Scikit-learn



\## 4. Models Implemented



\### Decision Tree

A Decision Tree classifier was trained to predict passenger survival using passenger details.



\### Random Forest

A Random Forest classifier was trained using multiple decision trees to predict passenger survival.



\## 5. Data Preparation

\- Selected relevant passenger features.

\- Handled missing numerical and categorical values using imputation.

\- Converted categorical features using One-Hot Encoding.

\- Divided the data into 80% training and 20% testing sets.

\- Used stratified sampling to preserve class distribution.



\## 6. Model Evaluation

Both models were evaluated using:

\- Accuracy

\- Precision

\- Recall

\- F1 Score

\- ROC-AUC

\- Confusion Matrix



\## 7. Results

The comparison results are saved in `outputs/model\_comparison\_results.csv`.



Separate confusion matrices are also saved for both models.



\## 8. Conclusion

This task provided practical experience in training Decision Tree and Random Forest models and comparing their classification performance on the Titanic dataset.

