from flask import Flask, render_template
from flask import request
import pandas as pd
import sqlite3
import os
from datetime import datetime
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Database file location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "student.db")
CSV_PATH = os.path.join(BASE_DIR, "student_data.csv")


# STEP 1: Create database

def create_database():

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            study_hours REAL,
            predicted_marks REAL,
            date TEXT
        )
    """)

    # Check existing table columns
    columns = [
        row[1] for row in
        conn.execute("PRAGMA table_info(predictions)").fetchall()
    ]

    # Add missing columns
    if "study_hours" not in columns:
        conn.execute("ALTER TABLE predictions ADD COLUMN study_hours REAL")

    if "predicted_marks" not in columns:
        conn.execute("ALTER TABLE predictions ADD COLUMN predicted_marks REAL")

    if "date" not in columns:
        conn.execute("ALTER TABLE predictions ADD COLUMN date TEXT")

    conn.commit()
    conn.close()


create_database()

# STEP 2: Load dataset

data = pd.read_csv(CSV_PATH)

X = data[["study_hours"]]
y = data["marks"]


# STEP 3: Train ML model

model = LinearRegression()
model.fit(X, y)


# STEP 4: Home page and prediction

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        hours = float(request.form["hours"])

        if hours < 1 or hours > 10:
            return "Please enter study hours between 1 and 10."

        result = model.predict(
            pd.DataFrame({"study_hours": [hours]})
        )

        prediction = round(float(result[0]), 2)

        # STEP 5: Save prediction in SQLite

        conn = sqlite3.connect(DB_PATH)

        conn.execute(
            """
            INSERT INTO predictions
            (study_hours, predicted_marks, date)
            VALUES (?, ?, ?)
            """,
            (
                hours,
                prediction,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
        )

        conn.commit()
        conn.close()

        print("Prediction saved successfully!")

    return render_template(
        "index.html",
        prediction=prediction
    )


# STEP 6: Display prediction history

@app.route("/history")
def history():

    conn = sqlite3.connect(DB_PATH)

    records = conn.execute(
        """SELECT id, study_hours, predicted_marks, date
           FROM predictions
           ORDER BY id DESC"""
    ).fetchall()

    conn.close()

    table_rows = ""

    for record in records:
        table_rows += f"""
        <tr>
            <td>{record[0]}</td>
            <td>{record[1]}</td>
            <td>{record[2]}</td>
            <td>{record[3]}</td>
        </tr>
        """

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Prediction History</title>
        <link rel="stylesheet"
        href="/static/style.css">
    </head>

    <body>

        <h1>Student Prediction History</h1>

        <div class="history-container">

            <table>
                <tr>
                    <th>ID</th>
                    <th>Study Hours</th>
                    <th>Predicted Marks</th>
                    <th>Date</th>
                </tr>

                {table_rows}

            </table>

        </div>

        <a href="/">Back to Home</a>

    </body>
    </html>
    """


# STEP 7: Run Flask application

if __name__ == "__main__":
    app.run(debug=True)