import pandas as pd
import os

INPUT_PATH = "ml/data/student_dataset.csv"
OUTPUT_PATH = "ml/data/processed_students.csv"


def create_performance_category(cgpa):
    if cgpa >= 8.0:
        return "High"
    elif cgpa >= 6.0:
        return "Medium"
    else:
        return "Low"


def clean_real_student_data():
    df = pd.read_csv(INPUT_PATH)

    print("Original dataset shape:", df.shape)
    print("\nOriginal columns:")
    print(df.columns.tolist())

    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove columns that are not useful for prediction
    columns_to_drop = ["Student_ID", "Name", "Country"]

    for col in columns_to_drop:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Create target column from CGPA
    if "CGPA" not in df.columns:
        raise ValueError("CGPA column not found in dataset.")

    df["Performance_Category"] = df["CGPA"].apply(create_performance_category)

    # Drop CGPA because it was used to create target
    df = df.drop(columns=["CGPA"])

    # Fix numeric value ranges
    if "Attendance_Percentage" in df.columns:
        df["Attendance_Percentage"] = df["Attendance_Percentage"].clip(0, 100)

    if "Age" in df.columns:
        df["Age"] = df["Age"].clip(15, 35)

    if "Backlogs" in df.columns:
        df["Backlogs"] = df["Backlogs"].clip(0, 20)

    # Fill missing numeric values with median
    numeric_columns = df.select_dtypes(include=["int64", "float64"]).columns

    for col in numeric_columns:
        df[col] = df[col].fillna(df[col].median())

    # Fill missing categorical values with mode
    categorical_columns = df.select_dtypes(include=["object"]).columns

    for col in categorical_columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nFinal columns after cleaning:")
    print(df.columns.tolist())

    print("\nPerformance category distribution:")
    print(df["Performance_Category"].value_counts())

    os.makedirs("ml/data", exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nCleaned dataset saved at:", OUTPUT_PATH)


if __name__ == "__main__":
    clean_real_student_data()