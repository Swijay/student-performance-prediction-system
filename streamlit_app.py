import streamlit as st
import requests
import json

st.title("Student Performance Prediction System")

st.markdown("""
This application predicts student academic performance based on various factors.
Please fill in the details below and click 'Predict' to get the results.
""")

# API endpoint
API_URL = "http://localhost:8000/predict"

# Create a form for input
with st.form("prediction_form"):
    st.subheader("Student Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=16, max_value=30, value=20, step=1)
        gender = st.selectbox("Gender", ["Male", "Female"])
        department = st.selectbox("Department", ["Computer Science", "Engineering", "Business", "Arts", "Science"])
        year_of_study = st.selectbox("Year of Study", [1, 2, 3, 4])
        attendance_percentage = st.slider("Attendance Percentage", 0.0, 100.0, 85.0, step=0.1)
        scholarship = st.selectbox("Scholarship", ["Yes", "No"])
        state = st.text_input("State", placeholder="e.g., California")

    with col2:
        backlogs = st.number_input("Backlogs", min_value=0, max_value=10, value=0, step=1)
        placement_status = st.selectbox("Placement Status", ["Placed", "Not Placed", "Pending"], index=2)
        quiz_average = st.slider("Quiz Average", 0.0, 100.0, 75.0, step=0.1)
        assignment_average = st.slider("Assignment Average", 0.0, 100.0, 80.0, step=0.1)
        midterm_score = st.slider("Midterm Score", 0.0, 100.0, 70.0, step=0.1)
        study_hours_per_week = st.number_input("Study Hours Per Week", min_value=0, max_value=168, value=20, step=1)

    submitted = st.form_submit_button("Predict Performance")

if submitted:
    # Prepare the data
    student_data = {
        "Age": age,
        "Gender": gender,
        "Department": department,
        "Year_of_Study": year_of_study,
        "Attendance_Percentage": attendance_percentage,
        "Scholarship": scholarship,
        "State": state,
        "Backlogs": backlogs,
        "Placement_Status": placement_status if placement_status != "Pending" else None,
        "Quiz_Average": quiz_average,
        "Assignment_Average": assignment_average,
        "Midterm_Score": midterm_score,
        "Study_Hours_Per_Week": study_hours_per_week
    }

    try:
        # Make API call
        response = requests.post(API_URL, json=student_data)
        response.raise_for_status()
        result = response.json()

        # Display results
        st.success("Prediction completed successfully!")

        st.subheader("Prediction Results")
        st.write(f"**Predicted Performance:** {result['predicted_performance']}")
        st.write(f"**Confidence:** {result['confidence']:.2f}")
        st.write(f"**Risk Level:** {result['risk_level']}")

        st.subheader("Recommended Interventions")
        if result['interventions']:
            for intervention in result['interventions']:
                st.write(f"- {intervention}")
        else:
            st.write("No specific interventions recommended.")

    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to the prediction API: {e}")
        st.info("Please make sure the backend server is running on http://localhost:8000")
    except json.JSONDecodeError:
        st.error("Error parsing the API response.")
    except KeyError as e:
        st.error(f"Unexpected response format: missing key {e}")