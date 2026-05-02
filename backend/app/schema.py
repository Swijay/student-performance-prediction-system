from pydantic import BaseModel

class StudentInput(BaseModel):
    Age: int
    Gender: str
    Department: str
    Year_of_Study: int
    Attendance_Percentage: float
    Scholarship: str
    State: str
    Backlogs: int
    Placement_Status: str | None = None
    Quiz_Average: float
    Assignment_Average: float
    Midterm_Score: float
    Study_Hours_Per_Week: int