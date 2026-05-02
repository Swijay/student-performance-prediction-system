import pandas as pd
import os

INPUT_PATH = "ml/data/processed_students.csv"
OUTPUT_PATH = "ml/data/feature_engineered_students.csv"


def create_features():
    df = pd.read_csv(INPUT_PATH)

    print("Dataset loaded successfully.")
    print("Original shape:", df.shape)

    # Attendance risk
    if "Attendance_Percentage" in df.columns:
        df["Attendance_Risk"] = df["Attendance_Percentage"].apply(
            lambda x: 1 if x < 60 else 0
        )

    # Backlog risk
    if "Backlogs" in df.columns:
        df["Backlog_Risk"] = df["Backlogs"].apply(
            lambda x: 1 if x > 0 else 0
        )

    # Senior student flag
    if "Year_of_Study" in df.columns:
        df["Senior_Student"] = df["Year_of_Study"].apply(
            lambda x: 1 if x >= 3 else 0
        )

    # Overall risk score
    risk_columns = []

    if "Attendance_Risk" in df.columns:
        risk_columns.append("Attendance_Risk")

    if "Backlog_Risk" in df.columns:
        risk_columns.append("Backlog_Risk")

    if risk_columns:
        df["Overall_Risk_Score"] = df[risk_columns].sum(axis=1)

    print("\nNew columns after feature engineering:")
    print(df.columns.tolist())

    print("\nFinal shape:", df.shape)

    os.makedirs("ml/data", exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nFeature engineered dataset saved at:", OUTPUT_PATH)


if __name__ == "__main__":
    create_features()