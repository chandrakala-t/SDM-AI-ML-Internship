\# Task 2 – Exploratory Data Analysis (EDA)



\## 1. Introduction

This task performs Exploratory Data Analysis (EDA) on the Titanic dataset to understand the data, identify patterns, and explore factors related to passenger survival.



\## 2. Dataset

\- Dataset: Titanic Training Dataset (`train.csv`)

\- Rows: 891

\- Columns: 12



\## 3. Tools and Libraries

\- Python

\- Pandas

\- NumPy

\- Matplotlib

\- Seaborn

\- Jupyter Notebook



\## 4. Visualizations and Insights



\### 1. Survival Distribution

\- Visualized the number of passengers who survived and did not survive.

\- 549 passengers (61.62%) did not survive.

\- 342 passengers (38.38%) survived.

\- The number of passengers who did not survive was higher.



\### 2. Survival by Gender

\- Compared survival between male and female passengers.

\- Female passengers had a much higher survival rate than male passengers.

\- More male passengers did not survive.



\### 3. Passenger Class Distribution

\- Visualized the distribution of passengers across the three passenger classes.

\- Third-class passengers formed the largest group.

\- Second-class passengers formed the smallest group.



\### 4. Age Distribution

\- Used a histogram to understand the age distribution.

\- The average passenger age was approximately 29.36 years.

\- Most passengers were concentrated in the younger and middle-age ranges.



\### 5. Fare Distribution

\- Used a histogram to understand the distribution of passenger fares.

\- The average fare was approximately 32.20.

\- The distribution was right-skewed, with some passengers paying considerably higher fares.



\### 6. Correlation Heatmap

\- Used a correlation heatmap to examine relationships between numerical features.

\- `Sex\_male` showed a negative correlation with survival (-0.54).

\- `Pclass` showed a negative correlation with survival (-0.34).

\- `Fare\_Capped` and `HasCabin` each showed a positive correlation with survival (approximately 0.32).



\*Note: Correlation indicates association, not causation.\*



\## 5. Conclusion

EDA helped identify patterns in passenger survival and understand the relationships between different features. Gender, passenger class, fare, and cabin information showed useful associations with survival.



All six visualizations and their corresponding analysis are available in the Jupyter Notebook.

