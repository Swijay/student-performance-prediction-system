import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = "ml/data/feature_engineered_students.csv"

MODEL_PATH = "backend/models/student_model.pkl"
ENCODER_PATH = "backend/models/label_encoder.pkl"
COLUMNS_PATH = "backend/models/model_columns.pkl"

REPORT_PATH = "ml/outputs/model_report.txt"


def train_model():
    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    target_column = "Performance_Category"

    if target_column not in df.columns:
        raise ValueError("Performance_Category column not found.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Convert categorical columns into numeric columns
    X = pd.get_dummies(X, drop_first=True)

    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("\nTarget classes:")
    print(label_encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    )

    print("\nModel Accuracy:", accuracy)
    print("\nClassification Report:")
    print(report)

    os.makedirs("backend/models", exist_ok=True)
    os.makedirs("ml/outputs", exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    joblib.dump(X.columns.tolist(), COLUMNS_PATH)

    with open(REPORT_PATH, "w") as f:
        f.write("STUDENT PERFORMANCE PREDICTION MODEL REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Model Accuracy: {accuracy}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    print("\nModel saved successfully.")
    print("Model:", MODEL_PATH)
    print("Label Encoder:", ENCODER_PATH)
    print("Model Columns:", COLUMNS_PATH)
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    train_model()