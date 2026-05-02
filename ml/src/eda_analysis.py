import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATA_PATH = "ml/data/processed_students.csv"
OUTPUT_DIR = "ml/outputs"


def run_eda():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")
    print("\nDataset shape:")
    print(df.shape)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nStatistical summary:")
    print(df.describe())

    with open(f"{OUTPUT_DIR}/eda_summary.txt", "w") as f:
        f.write("STUDENT PERFORMANCE DATASET EDA SUMMARY\n")
        f.write("=" * 50 + "\n\n")

        f.write(f"Dataset Shape: {df.shape}\n\n")

        f.write("Columns:\n")
        for col in df.columns:
            f.write(f"- {col}\n")

        f.write("\n\nMissing Values:\n")
        f.write(str(df.isnull().sum()))

        f.write("\n\nDuplicate Rows:\n")
        f.write(str(df.duplicated().sum()))

        f.write("\n\nStatistical Summary:\n")
        f.write(str(df.describe()))

    # Performance Category Distribution
    if "Performance_Category" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.countplot(data=df, x="Performance_Category")
        plt.title("Performance Category Distribution")
        plt.xlabel("Performance Category")
        plt.ylabel("Number of Students")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/performance_category_distribution.png")
        plt.close()

    # Attendance Distribution
    if "Attendance_Percentage" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(df["Attendance_Percentage"], kde=True)
        plt.title("Attendance Percentage Distribution")
        plt.xlabel("Attendance Percentage")
        plt.ylabel("Number of Students")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/attendance_distribution.png")
        plt.close()

    # Backlogs Distribution
    if "Backlogs" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.countplot(data=df, x="Backlogs")
        plt.title("Backlogs Distribution")
        plt.xlabel("Number of Backlogs")
        plt.ylabel("Number of Students")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/backlogs_distribution.png")
        plt.close()

    # Attendance vs Performance
    if "Attendance_Percentage" in df.columns and "Performance_Category" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(
            data=df,
            x="Performance_Category",
            y="Attendance_Percentage"
        )
        plt.title("Attendance vs Performance Category")
        plt.xlabel("Performance Category")
        plt.ylabel("Attendance Percentage")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/attendance_vs_performance.png")
        plt.close()

    # Backlogs vs Performance
    if "Backlogs" in df.columns and "Performance_Category" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(
            data=df,
            x="Performance_Category",
            y="Backlogs"
        )
        plt.title("Backlogs vs Performance Category")
        plt.xlabel("Performance Category")
        plt.ylabel("Backlogs")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/backlogs_vs_performance.png")
        plt.close()

    # Gender vs Performance
    if "Gender" in df.columns and "Performance_Category" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.countplot(
            data=df,
            x="Gender",
            hue="Performance_Category"
        )
        plt.title("Gender vs Performance Category")
        plt.xlabel("Gender")
        plt.ylabel("Number of Students")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/gender_vs_performance.png")
        plt.close()

    # Department vs Performance
    if "Department" in df.columns and "Performance_Category" in df.columns:
        plt.figure(figsize=(12, 6))
        sns.countplot(
            data=df,
            x="Department",
            hue="Performance_Category"
        )
        plt.title("Department vs Performance Category")
        plt.xlabel("Department")
        plt.ylabel("Number of Students")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/department_vs_performance.png")
        plt.close()

    # Correlation Heatmap
    numeric_df = df.select_dtypes(include=["int64", "float64"])

    if numeric_df.shape[1] > 1:
        plt.figure(figsize=(10, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png")
        plt.close()

    print("\nEDA completed successfully.")
    print("Charts and summary saved inside:", OUTPUT_DIR)


if __name__ == "__main__":
    run_eda()