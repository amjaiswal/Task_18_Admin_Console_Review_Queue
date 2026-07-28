import joblib
import pandas as pd

# Load model
model = joblib.load("models/model.pkl")
encoder = joblib.load("models/label_encoder.pkl")

print("=" * 60)
print("PlaceMux - Explainability Demo")
print("=" * 60)

match_score = int(input("Enter Match Score (0-100): "))

sample = pd.DataFrame({
    "Match_Score": [match_score]
})

prediction = model.predict(sample)

status = encoder.inverse_transform(prediction)[0]

print("\nRecommendation Status")
print(status)

print("\nExplanation")

if match_score >= 95:
    print("Excellent skill alignment with the job requirements.")

elif match_score >= 90:
    print("Strong skill match suitable for recommendation.")

elif match_score >= 85:
    print("Good match but may require additional review.")

else:
    print("Low confidence recommendation. Manual review suggested.")