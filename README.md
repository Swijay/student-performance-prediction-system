# 🚀 Student Performance Prediction System

A professional machine learning solution designed to predict student academic performance, identify at-risk learners, and recommend actionable interventions to improve learning outcomes.

## 📌 Overview

This project combines data science, predictive modeling, and interactive application design to deliver an end-to-end student performance prediction system. The system uses student demographic, academic, and behavioral data to estimate performance categories and recommend targeted support.

## 🎯 Business Problem

Educational institutions need a reliable way to identify students who may fall behind academically before it escalates. Early detection of risk factors enables educators to deploy interventions, reduce dropout rates, and improve overall academic success.

### Business Goals
- Identify students at risk of poor performance
- Deliver personalized recommendations for improvement
- Support data-driven decisions for faculty and counselors
- Enhance student retention and course completion rates

## 🧠 Solution Approach

The system applies supervised machine learning to categorize student performance using a combination of numeric and categorical features. It then calculates risk levels and generates intervention suggestions based on key academic indicators.

### Key Capabilities
- Predict academic performance category
- Estimate confidence score for model predictions
- Compute risk levels from attendance, backlogs, and exam scores
- Recommend tailored actions to improve student outcomes

## 📊 Dataset

The dataset includes student records with the following feature categories:
- Demographics: age, gender, department, state
- Academic indicators: attendance percentage, quiz average, assignment average, midterm score
- Behavior metrics: study hours per week, backlog count, scholarship status
- Outcome-related fields: placement status, predicted performance

> Note: The system is designed to support future expansion with additional academic and engagement features.

## 🏗 Project Structure

```
student-performance-prediction-system/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI application entrypoint
│   │   ├── predictor.py         # Prediction pipeline and feature transformations
│   │   ├── schema.py            # Request models and validation
│   │   └── intervention.py      # Risk scoring and intervention logic
│   └── models/                  # Serialized trained models and encoders
├── frontend/                     # Optional Next.js frontend implementation
├── ml/
│   ├── data/                     # Raw and processed datasets
│   ├── notebooks/                # Exploratory data analysis notebooks
│   └── src/                      # Model training and evaluation scripts
├── streamlit_app.py              # Streamlit user interface
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

## 🚧 Pipeline and Engineering

The project pipeline includes the following stages:

1. **Data collection**: Load student records and clean missing or invalid entries
2. **Feature engineering**: Generate risk indicators and normalize academic metrics
3. **Model training**: Train a classification model using historical performance data
4. **Serialization**: Save trained model and preprocessors with Joblib
5. **API serving**: Use FastAPI to expose prediction endpoints
6. **User interface**: Streamlit app for form-based input and result visualization

## 🔍 Explainability

Explainability is essential for trust in educational applications. This system includes:
- **Risk signals** derived from attendance, backlogs, and exam scores
- **Confidence estimates** for each prediction
- **Intervention explanations** tied to student-specific risk factors

## 🧩 Model Improvements

Potential model improvements include:
- enhancing feature selection with correlation analysis
- adding additional academic indicators like final exam scores and class participation
- incorporating temporal data to capture performance trends over time
- using model explainability tools such as SHAP or LIME for interpretability

## 🔮 Future Scope

Future enhancements can include:
- adaptive learning suggestions based on skills gap analysis
- integration with student information systems (SIS)
- predictive alerts for faculty and advisors
- mobile-friendly dashboard and parent engagement interface
- multi-class granular prediction such as subject-level performance

## 🚀 Deployment

### Run the backend API

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

### Run the Streamlit dashboard

```bash
venv\Scripts\activate
python -m streamlit run streamlit_app.py
```

### Access points
- Streamlit UI: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`

## 📈 Monitoring

Key monitoring considerations for production:
- Track API latency and error rates
- Log prediction requests and feature distributions
- Monitor model drift and data quality changes
- Implement alerts for unusual student risk patterns

## 💼 Business Integration

This system can be integrated with institutional workflows to:
- provide early warning dashboards for academic advisors
- generate automated reports for student support teams
- align interventions with counseling programs
- measure the impact of support actions over time

## 📊 Dashboard Enhancements

Recommended dashboard upgrades:
- student risk heatmaps and trend charts
- feature impact visualizations for explainability
- exportable intervention plans for counselors
- user role-based access for administrators and instructors

## 🛠 Installation

### Prerequisites
- Python 3.8+
- Git

### Setup

```bash
git clone https://github.com/yourusername/student-performance-prediction-system.git
cd student-performance-prediction-system
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 🔌 API Endpoint

### POST /predict
Use this endpoint to predict a student's performance.

**Example request body:**
```json
{
  "Age": 20,
  "Gender": "Male",
  "Department": "Computer Science",
  "Year_of_Study": 3,
  "Attendance_Percentage": 85.5,
  "Scholarship": "Yes",
  "State": "California",
  "Backlogs": 0,
  "Placement_Status": "Not Placed",
  "Quiz_Average": 78.5,
  "Assignment_Average": 82.0,
  "Midterm_Score": 75.0,
  "Study_Hours_Per_Week": 25
}
```

**Example response:**
```json
{
  "predicted_performance": "Good",
  "confidence": 0.87,
  "risk_level": "Low",
  "interventions": [
    "Maintain current study habits",
    "Continue regular attendance"
  ]
}
```

## 📄 License

This project is provided for educational and demo purposes. Modify and extend as needed for your own business use cases.

---

**Author: Swijay** 👨‍💻