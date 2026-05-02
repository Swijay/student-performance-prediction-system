import pandas as pd
import joblib

MODEL_PATH = "backend/models/student_model.pkl"
ENCODER_PATH = "backend/models/label_encoder.pkl"
COLUMNS_PATH = "backend/models/model_columns.pkl"

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)
model_columns = joblib.load(COLUMNS_PATH)


def predict_performance(student_data):
    df = pd.DataFrame([student_data])

    # Remove Placement_Status if user sends it
    if "Placement_Status" in df.columns:
        df = df.drop(columns=["Placement_Status"])

    # Feature engineering same as training
    if "Attendance_Percentage" in df.columns:
        df["Attendance_Risk"] = df["Attendance_Percentage"].apply(
            lambda x: 1 if x < 60 else 0
        )

    if "Backlogs" in df.columns:
        df["Backlog_Risk"] = df["Backlogs"].apply(
            lambda x: 1 if x > 0 else 0
        )

    if "Year_of_Study" in df.columns:
        df["Senior_Student"] = df["Year_of_Study"].apply(
            lambda x: 1 if x >= 3 else 0
        )

    risk_columns = []

    if "Attendance_Risk" in df.columns:
        risk_columns.append("Attendance_Risk")

    if "Backlog_Risk" in df.columns:
        risk_columns.append("Backlog_Risk")

    if risk_columns:
        df["Overall_Risk_Score"] = df[risk_columns].sum(axis=1)

    # Convert categorical data to numeric using one-hot encoding
    df = pd.get_dummies(df, drop_first=True)

    # Add missing columns
    for col in model_columns:
        if col not in df.columns:
            df[col] = 0

    # Keep same column order as training
    df = df[model_columns]

    prediction = model.predict(df)[0]
    probabilities = model.predict_proba(df)[0]

    predicted_label = label_encoder.inverse_transform([prediction])[0]
    confidence = round(float(max(probabilities)) * 100, 2)

    return predicted_label, confidence