from preprocess import load_data, preprocess


def explain(row):

    if row["Match_Score"] >= 95:
        reason = "Excellent skill alignment with the job requirements."

    elif row["Match_Score"] >= 90:
        reason = "Strong skill match suitable for recommendation."

    elif row["Match_Score"] >= 85:
        reason = "Good match but may require additional review."

    else:
        reason = "Low confidence recommendation. Manual review suggested."

    return reason


if __name__ == "__main__":

    df = load_data("data/recommendations.csv")
    df = preprocess(df)

    df["Explanation"] = df.apply(explain, axis=1)

    print("=" * 60)
    print("Recommendation Explainability")
    print("=" * 60)

    print(
        df[
            [
                "Student_Name",
                "Job_Role",
                "Match_Score",
                "Explanation"
            ]
        ]
    )

    df.to_csv(
        "outputs/explainable_recommendations.csv",
        index=False
    )

    print("\nSaved -> outputs/explainable_recommendations.csv")