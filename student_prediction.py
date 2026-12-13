
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("students.csv")

# Separate input and output
X = data[["Study_Hours", "Attendance", "Previous_Marks"]]
y = data["Final_Marks"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict marks
predictions = model.predict(X_test)

# Check model performance
print("Actual Marks:", list(y_test))
print("Predicted Marks:", predictions.round(2))

print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Predict marks for a new student

print("\nSTUDENT MARKS PREDICTION")

study_hours = float(input("Enter daily study hours: "))
attendance = float(input("Enter attendance percentage: "))
previous_marks = float(input("Enter previous marks: "))

# Create input data
new_student = pd.DataFrame({
    "Study_Hours": [study_hours],
    "Attendance": [attendance],
    "Previous_Marks": [previous_marks]
})

# Predict final marks
result = model.predict(new_student)

print("\nPredicted Final Marks:", round(result[0], 2))
