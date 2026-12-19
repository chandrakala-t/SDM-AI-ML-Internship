import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("WEEK 3 - MODEL EVALUATION")
print("=" * 55)

print("\nDataset shape:", df.shape)

features = [
    "Pclass", "Sex", "Age", "SibSp",
    "Parch", "Fare", "Embarked"
]

X = df[features]
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

numerical_features = [
    "Pclass", "Age", "SibSp", "Parch", "Fare"
]

categorical_features = ["Sex", "Embarked"]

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

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)
roc_auc = roc_auc_score(y_test, probabilities)

print("\nMODEL EVALUATION RESULTS")
print("-" * 55)

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix:")
print(cm)

metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],
    "Score": [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ]
})

metrics.to_csv(
    OUTPUT_DIR / "evaluation_metrics.csv",
    index=False
)

cm_df = pd.DataFrame(
    cm,
    index=["Actual 0", "Actual 1"],
    columns=["Predicted 0", "Predicted 1"]
)

cm_df.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Survived", "Survived"]
).plot(cmap="Blues")

plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=150
)
plt.close()

RocCurveDisplay.from_predictions(
    y_test,
    probabilities
)

plt.title("Logistic Regression - ROC Curve")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "roc_curve.png",
    dpi=150
)
plt.close()

tn, fp, fn, tp = cm.ravel()

report = f"""
MODEL EVALUATION INTERPRETATION

Model: Logistic Regression
Dataset: Titanic
Target: Passenger Survival

Accuracy: {accuracy:.4f}
Precision: {precision:.4f}
Recall: {recall:.4f}
F1 Score: {f1:.4f}
ROC-AUC: {roc_auc:.4f}

Confusion Matrix Interpretation:

True Negatives: {tn}
False Positives: {fp}
False Negatives: {fn}
True Positives: {tp}

The model correctly identified {tp} passengers
who survived and {tn} passengers who did not survive.

It incorrectly predicted {fp} passengers as survivors
and missed {fn} actual survivors.

Precision measures how many predicted survivors
were actually survivors.

Recall measures how many actual survivors
were correctly identified.

F1 Score balances precision and recall.

ROC-AUC measures how well the model distinguishes
between the two survival classes.

The results represent performance on the held-out
test dataset.
"""

(OUTPUT_DIR / "evaluation_report.txt").write_text(
    report,
    encoding="utf-8"
)

print("\nAll evaluation files saved successfully!")
print("TASK 3 COMPLETED SUCCESSFULLY!")
