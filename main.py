import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load dataset
data = pd.read_csv("student_data.csv")
print(data.columns.tolist())
print(data.head())

# 2. Separate input and output
X = data[["study_hours"]]
y = data["marks"]

# 3. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create ML model
model = LinearRegression()

# 5. Train the model
model.fit(X_train, y_train)

# 6. Predict test data
y_pred = model.predict(X_test)

# 7. Evaluate model
print("\n--- MODEL EVALUATION ---")

print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))

print("R2 Score:", r2_score(y_test, y_pred))

# 8. Get user input
hours = float(input("\nEnter study hours: "))

# 9. Predict marks
prediction = model.predict(
    pd.DataFrame({"study_hours": [hours]})
)

print("Predicted marks:", round(prediction[0], 2))

# Graph visualization
plt.scatter(
    data["study_hours"],
    data["marks"],
    color="blue",
    label="Actual Marks"
)

plt.plot(
    data["study_hours"],
    model.predict(X),
    color="red",
    label="Predicted Marks"
)

plt.xlabel("Study Hours")
plt.ylabel("Student Marks")
plt.title("Student Marks Prediction")

plt.legend()
plt.grid()

plt.show()
