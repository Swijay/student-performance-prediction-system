import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

DATA_PATH = "ml/data/feature_engineered_students.csv"

MODEL_PATH = "backend/models/student_model.pkl"
ENCODER_PATH = "backend/models/label_encoder.pkl"
COLUMNS_PATH = "backend/models/model_columns.pkl"

OUTPUT_DIR = "ml/outputs"


def evaluate_model():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    target_column = "Performance_Category"

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X = pd.get_dummies(X, drop_first=True)

    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    model_columns = joblib.load(COLUMNS_PATH)

    # Align columns with training columns
    for col in model_columns:
        if col not in X.columns:
            X[col] = 0

    X = X[model_columns]

    y_encoded = label_encoder.transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    )

    print("Evaluation Accuracy:", accuracy)
    print("\nClassification Report:")
    print(report)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
        cmap="Blues"
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png")
    plt.close()

    # Feature Importance
    if hasattr(model, "feature_importances_"):
        feature_importance = pd.DataFrame({
            "Feature": model_columns,
            "Importance": model.feature_importances_
        })

        feature_importance = feature_importance.sort_values(
            by="Importance",
            ascending=False
        ).head(15)

        plt.figure(figsize=(10, 6))
        sns.barplot(
            data=feature_importance,
            x="Importance",
            y="Feature"
        )
        plt.title("Top 15 Feature Importance")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/feature_importance.png")
        plt.close()

    with open(f"{OUTPUT_DIR}/evaluation_report.txt", "w") as f:
        f.write("MODEL EVALUATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Accuracy: {accuracy}\n\n")
        f.write(report)

    print("\nEvaluation completed.")
    print("Confusion matrix saved at: ml/outputs/confusion_matrix.png")
    print("Feature importance saved at: ml/outputs/feature_importance.png")
    print("Evaluation report saved at: ml/outputs/evaluation_report.txt")


if __name__ == "__main__":
    evaluate_model()