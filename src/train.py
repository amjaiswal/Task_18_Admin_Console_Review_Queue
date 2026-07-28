import joblib

from sklearn.ensemble import RandomForestClassifier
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

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Save Model
joblib.dump(model, "models/model.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")

print("=" * 60)
print("Explainability Model Trained Successfully")
print("=" * 60)

print(f"Training Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

print("\nModel saved to models/model.pkl")