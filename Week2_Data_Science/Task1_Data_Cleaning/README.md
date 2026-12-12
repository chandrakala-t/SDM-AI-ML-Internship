# Task 1 – Data Cleaning: Titanic Dataset

## 1. Introduction

The objective of this task is to clean and prepare the Titanic dataset for further data analysis and machine learning.

The dataset was downloaded from Kaggle and contains passenger information such as age, gender, passenger class, ticket fare, cabin and survival status.

**Dataset Details:**
- Dataset Name: Titanic Dataset
- Source: Kaggle
- Original File: `train.csv`
- Total Rows: 891
- Total Columns: 12

## 2. Tools and Libraries Used

The following tools and Python libraries were used:

- **Python:** Main programming language.
- **Jupyter Notebook:** Used to write and execute Python code.
- **Pandas:** Used for loading, inspecting and cleaning data.
- **NumPy:** Used for numerical operations.
- **Matplotlib:** Used for creating visualisations.
- **Seaborn:** Used for statistical visualisations.

## 3. Data Inspection

The dataset was loaded using Pandas `read_csv()`.

The following functions were used:
- `head()` – Displays the first five rows.
- `shape` – Checks the number of rows and columns.
- `info()` – Displays column names, data types and non-null values.
- `isnull().sum()` – Identifies missing values.

## 4. Missing Value Detection and Handling

Missing values were identified in three columns.

| Column | Missing Values | Percentage |
|---|---:|---:|
| Age | 177 | 19.87% |
| Cabin | 687 | 77.10% |
| Embarked | 2 | 0.22% |

**Handling Methods:**

1. **Age:** Missing values were replaced using the median because the median is less affected by extreme values.
2. **Embarked:** Missing values were replaced using the mode (most frequent category).
3. **Cabin:** Missing values were replaced with the label `Unknown` to preserve the information that cabin details were unavailable.

A new column called `HasCabin` was created:
- 1 – Cabin information is available.
- 0 – Cabin information is missing.

## 5. Outlier Detection and Handling

Outliers were detected using the Interquartile Range (IQR) method.

The IQR method uses the first quartile (Q1), third quartile (Q3) and interquartile range.

**Formula:**

IQR = Q3 - Q1

Lower Limit = Q1 - 1.5 × IQR

Upper Limit = Q3 + 1.5 × IQR

The following outliers were detected:

| Column | Number of Outliers |
|---|---:|
| Age | 66 |
| Fare | 116 |
| SibSp | 46 |
| Parch | 213 |

**Outlier Handling:**

- Fare outliers were handled using capping.
- A new column named `Fare_Capped` was created.
- Extreme fare values were limited to the calculated IQR boundaries.
- The original `Fare` column was preserved.
- Age, SibSp and Parch values were retained because they may represent genuine passenger records.

Boxplots were created using Seaborn to compare fare values before and after capping.

## 6. Categorical Encoding

Categorical data was converted into numerical values using Pandas `get_dummies()`.

The following columns were encoded:
- Sex
- Embarked

New encoded columns:
- `Sex_male`
- `Embarked_Q`
- `Embarked_S`

The parameter `drop_first=True` was used to avoid redundant dummy columns.

## 7. Final Dataset Verification

After completing the cleaning operations, the cleaned dataset was verified.

**Final Dataset Details:**

- Total Rows: 891
- Total Columns: 15
- Total Missing Values: 0
- Duplicate Rows: 0

The cleaned dataset was saved as:

`titanic_cleaned.csv`

The original dataset was preserved without modification.

## 8. Conclusion

The Titanic dataset was successfully cleaned and prepared for further analysis.

Missing values were handled using appropriate methods, outliers were identified and treated, and categorical variables were converted into numerical representations.

The final cleaned dataset contains 891 records and 15 columns with no missing values or duplicate rows. It is ready for Exploratory Data Analysis (EDA) and Feature Engineering.