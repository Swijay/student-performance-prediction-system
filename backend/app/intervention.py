def get_risk_level(predicted_performance):
    if predicted_performance == "Low":
        return "High Risk"
    elif predicted_performance == "Medium":
        return "Medium Risk"
    else:
        return "Low Risk"


def get_interventions(student_data, predicted_performance):
    interventions = []

    if student_data.get("Attendance_Percentage", 100) < 60:
        interventions.append("Improve attendance through regular class participation.")

    if student_data.get("Backlogs", 0) > 0:
        interventions.append("Provide backlog-clearing support and subject mentoring.")

    if predicted_performance == "Low":
        interventions.append("Schedule weekly mentor follow-up.")
        interventions.append("Provide extra academic support and revision plan.")

    elif predicted_performance == "Medium":
        interventions.append("Monitor performance weekly.")
        interventions.append("Encourage consistent assignment and test preparation.")

    else:
        interventions.append("Student is performing well. Continue regular tracking.")

    return interventions