
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Page settings
st.set_page_config(
    page_title="Student Result Prediction",
    page_icon="🎓",
    layout="centered"
)

# Load dataset
data = pd.read_csv("students.csv")

# Prepare data
X = data[["Study_Hours", "Attendance", "Previous_Marks"]]
y = data["Final_Marks"]

# Train model
model = LinearRegression()
model.fit(X, y)

# App heading
st.title("🎓 Student Result Prediction")
st.write("Predict student academic performance using Machine Learning.")

st.divider()

# Input section
st.subheader("Enter Student Details")

hours = st.number_input("Daily Study Hours", 0.0, 24.0, 5.0)
attendance = st.number_input("Attendance (%)", 0.0, 100.0, 75.0)
previous = st.number_input("Previous Marks", 0.0, 100.0, 60.0)

if st.button("Predict Marks"):

    student = pd.DataFrame({
        "Study_Hours": [hours],
        "Attendance": [attendance],
        "Previous_Marks": [previous]
    })

    prediction = model.predict(student)[0]
    prediction = max(0, min(100, prediction))

    st.subheader("Prediction Result")

    st.metric("Predicted Final Marks", f"{prediction:.2f}/100")

    if prediction < 40:
        st.warning("Needs Improvement")
    elif prediction < 70:
        st.info("Good Performance")
    else:
        st.success("Excellent Performance")

    # Display chart
    st.subheader("Student Performance Chart")

    fig, ax = plt.subplots()
    ax.bar(
        ["Previous Marks", "Predicted Marks"],
        [previous, prediction]
    )

    ax.set_ylabel("Marks")
    ax.set_ylim(0, 100)

    st.pyplot(fig)
