\# Week 3 – Task 1: Linear and Logistic Regression



\## 1. Introduction

This task implements Linear Regression and Logistic Regression using the Titanic dataset. Both models are trained and evaluated using a train-test split.



\## 2. Dataset

\- Dataset: Titanic Training Dataset

\- Total records: 891

\- Source: Kaggle Titanic dataset



\## 3. Tools and Libraries

\- Python

\- Pandas

\- NumPy

\- Scikit-learn



\## 4. Linear Regression

Linear Regression was implemented to predict passenger fares using passenger class, age, family information, gender and embarkation port.



The dataset was divided into 80% training data and 20% testing data.



Evaluation metrics:

\- Mean Absolute Error (MAE)

\- Mean Squared Error (MSE)

\- Root Mean Squared Error (RMSE)

\- R² Score



\## 5. Logistic Regression

Logistic Regression was implemented to predict whether a passenger survived.



The model used passenger class, gender, age, family information, fare and embarkation port.



The dataset was divided into training and testing sets using stratified sampling.



Evaluation metrics:

\- Accuracy

\- Precision

\- Recall

\- F1 Score

\- Confusion Matrix



\## 6. Results

The evaluation results are saved in the outputs folder:

\- model\_evaluation\_results.csv

\- confusion\_matrix.csv



\## 7. Conclusion

This task provided practical experience in implementing two supervised machine learning algorithms. Linear Regression was used for predicting a continuous value, while Logistic Regression was used for binary classification.



The models were trained using a train-test split and evaluated using appropriate performance metrics.

