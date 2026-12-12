\# Task 3 – Feature Engineering



\## 1. Introduction

This task focuses on creating new meaningful features from the Titanic dataset and evaluating whether these features improve machine learning model performance.



\## 2. Dataset

\- Dataset: Titanic dataset

\- Original rows: 891



\## 3. Tools and Libraries

\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Jupyter Notebook



\## 4. Feature Engineering



The following five new features were created:



1\. \*\*FamilySize:\*\* Calculates the total family size using SibSp + Parch + 1.

2\. \*\*IsAlone:\*\* Identifies whether a passenger was travelling alone.

3\. \*\*Title:\*\* Extracts the passenger's title from the Name column.

4\. \*\*AgeGroup:\*\* Groups passengers into Child, Teenager, Adult, and Senior categories.

5\. \*\*FarePerPerson:\*\* Calculates the fare per person by dividing Fare by FamilySize.



All five engineered features had zero missing values.



\## 5. Model Performance Comparison



A Logistic Regression model was used to compare performance before and after feature engineering.



The same stratified train-test split (80:20) and random state (42) were used for both models.



| Metric | Baseline Model | Engineered Model |

|---|---:|---:|

| Accuracy | 81.56% | 83.24% |

| Precision | 79.03% | 80.00% |

| Recall | 71.01% | 75.36% |

| F1 Score | 74.81% | 77.61% |



\## 6. Result

The engineered model performed better than the baseline model across all four evaluation metrics.



\- Accuracy improved from 81.56% to 83.24%.

\- Precision improved from 79.03% to 80.00%.

\- Recall improved from 71.01% to 75.36%.

\- F1 Score improved from 74.81% to 77.61%.



\## 7. Conclusion

Feature engineering helped create useful information from existing Titanic dataset columns. The comparison showed an improvement in Logistic Regression model performance after adding the five engineered features.



The feature-engineered dataset and model comparison results are available in the respective project files.

