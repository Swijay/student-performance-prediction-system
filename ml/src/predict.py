import pandas as pd
import joblib

MODEL_PATH = "backend/models/student_model.pkl"
ENCODER_PATH = "backend/models/label_encoder.pkl"
COLUMNS_PATH = "backend/models/model_columns.pkl"


def create_prediction_features(df):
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

    # Senior student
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

    return df


def predict_student_performance(student_data):
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    model_columns = joblib.load(COLUMNS_PATH)

    df = pd.DataFrame([student_data])

    # Remove columns not used by model
    if "Placement_Status" in df.columns:
        df = df.drop(columns=["Placement_Status"])

    df = create_prediction_features(df)

    df = pd.get_dummies(df, drop_first=True)

    for col in model_columns:
        if col not in df.columns:
            df[col] = 0

    df = df[model_columns]

    prediction = model.predict(df)[0]
    probabilities = model.predict_proba(df)[0]

    predicted_label = label_encoder.inverse_transform([prediction])[0]
    confidence = round(float(max(probabilities)) * 100, 2)

    return predicted_label, confidence


if __name__ == "__main__":
    sample_student = {
        "Age": 21,
        "Gender": "Male",
        "Department": "Computer Science",
        "Year_of_Study": 3,
        "Attendance_Percentage": 72,
        "Hostel_Resident": "Yes",
        "Scholarship": "No",
        "State": "Gujarat",
        "Backlogs": 1,
        "Clubs": "Coding"
    }

    prediction, confidence = predict_student_performance(sample_student)

    print("Predicted Performance:", prediction)
    print("Confidence:", confidence, "%")