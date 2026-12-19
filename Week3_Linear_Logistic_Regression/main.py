import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, LogisticRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("WEEK 3 - LINEAR AND LOGISTIC REGRESSION")
print("=" * 55)

print("\nDataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

def create_preprocessor(numerical_features, categorical_features):

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor

print("\n\nPART 1: LINEAR REGRESSION")
print("-" * 55)

linear_features = [
    "Pclass", "Age", "SibSp", "Parch", "Sex", "Embarked"
]

X_linear = df[linear_features]
y_linear = df["Fare"]

X_train, X_test, y_train, y_test = train_test_split(
    X_linear,
    y_linear,
    test_size=0.2,
    random_state=42
)

linear_preprocessor = create_preprocessor(
    ["Pclass", "Age", "SibSp", "Parch"],
    ["Sex", "Embarked"]
)

linear_model = Pipeline([
    ("preprocessor", linear_preprocessor),
    ("model", LinearRegression())
])

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

mae = mean_absolute_error(y_test, linear_predictions)
mse = mean_squared_error(y_test, linear_predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, linear_predictions)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Mean Absolute Error:", round(mae, 4))
print("Mean Squared Error:", round(mse, 4))
print("Root Mean Squared Error:", round(rmse, 4))
print("R2 Score:", round(r2, 4))


print("\n\nPART 2: LOGISTIC REGRESSION")
print("-" * 55)

logistic_features = [
    "Pclass", "Sex", "Age", "SibSp",
    "Parch", "Fare", "Embarked"
]

X_logistic = df[logistic_features]
y_logistic = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X_logistic,
    y_logistic,
    test_size=0.2,
    random_state=42,
    stratify=y_logistic
)

logistic_preprocessor = create_preprocessor(
    ["Pclass", "Age", "SibSp", "Parch", "Fare"],
    ["Sex", "Embarked"]
)

logistic_model = Pipeline([
    ("preprocessor", logistic_preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)

accuracy = accuracy_score(y_test, logistic_predictions)
precision = precision_score(y_test, logistic_predictions, zero_division=0)
recall = recall_score(y_test, logistic_predictions, zero_division=0)
f1 = f1_score(y_test, logistic_predictions, zero_division=0)

cm = confusion_matrix(y_test, logistic_predictions)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nConfusion Matrix:")
print(cm)


results = pd.DataFrame([
    {
        "Model": "Linear Regression",
        "Metric": "MAE",
        "Value": mae
    },
    {
        "Model": "Linear Regression",
        "Metric": "MSE",
        "Value": mse
    },
    {
        "Model": "Linear Regression",
        "Metric": "RMSE",
        "Value": rmse
    },
    {
        "Model": "Linear Regression",
        "Metric": "R2 Score",
        "Value": r2
    },
    {
        "Model": "Logistic Regression",
        "Metric": "Accuracy",
        "Value": accuracy
    },
    {
        "Model": "Logistic Regression",
        "Metric": "Precision",
        "Value": precision
    },
    {
        "Model": "Logistic Regression",
        "Metric": "Recall",
        "Value": recall
    },
    {
        "Model": "Logistic Regression",
        "Metric": "F1 Score",
        "Value": f1
    }
])

results.to_csv(
    OUTPUT_DIR / "model_evaluation_results.csv",
    index=False
)

pd.DataFrame(
    cm,
    index=["Actual 0", "Actual 1"],
    columns=["Predicted 0", "Predicted 1"]
).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

print("\nResults saved successfully!")
print("Check the outputs folder.")

print("\nTASK 1 COMPLETED SUCCESSFULLY!")
