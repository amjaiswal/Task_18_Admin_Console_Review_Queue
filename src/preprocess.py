import pandas as pd


def load_data(filepath):
    return pd.read_csv(filepath)


def preprocess(df):

    df["Parsed_Skills"] = df["Skills"].apply(
        lambda x: [i.strip().lower() for i in x.split(",")]
    )

    return df


if __name__ == "__main__":

    df = load_data("data/recommendations.csv")
    df = preprocess(df)

    print("=" * 60)
    print("Recommendation Dataset Loaded")
    print("=" * 60)

    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    print("\nSample Data\n")

    print(
        df[
            [
                "Student_Name",
                "Parsed_Skills",
                "Recommendation_Status"
            ]
        ]
    )