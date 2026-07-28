import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from preprocess import load_data, preprocess


# Load dataset
df = load_data("data/recommendations.csv")
df = preprocess(df)

# Features
X = df[["Match_Score"]]

# Target
encoder = LabelEncoder()
y = encoder.fit_transform(df["Recommendation_Status"])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Load trained model
model = joblib.load("models/model.pkl")

# Prediction
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

labels = np.unique(np.concatenate((y_test, y_pred)))
cm = confusion_matrix(y_test, y_pred, labels=labels)

fprs = []

for i in range(len(labels)):
    TP = cm[i, i]
    FP = cm[:, i].sum() - TP
    FN = cm[i, :].sum() - TP
    TN = cm.sum() - (TP + FP + FN)

    if (FP + TN) > 0:
        fprs.append(FP / (FP + TN))

false_positive_rate = np.mean(fprs) if fprs else 0

print("=" * 60)
print("Explainability Model Evaluation")
print("=" * 60)

print(f"Accuracy            : {accuracy:.4f}")
print(f"Precision           : {precision:.4f}")
print(f"Recall              : {recall:.4f}")
print(f"False Positive Rate : {false_positive_rate:.4f}")

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=encoder.inverse_transform(labels),
        zero_division=0
    )
)