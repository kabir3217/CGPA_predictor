from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from sklearn.linear_model import LinearRegression
import io
from flask import render_template




# Initialize the Flask application
app = Flask(__name__)
# Enable Cross-Origin Resource Sharing (CORS)
CORS(app)

@app.route('/')
def home():
    return render_template('index.html')

# --- NEW: Global DataFrame to act as an in-memory database ---
# This will store the student data and grow as new data is added.
student_database = pd.DataFrame()

# Global variable to hold our trained machine learning model
model = None

def train_model():
    """
    --- MODIFIED: This function now trains/retrains the model using the global student_database ---
    It is called on startup and every time new data is added.
    """
    global model, student_database

    # We need at least 2 data points to train a linear regression model
    if student_database.shape[0] < 2:
        print("Not enough data to train the model yet. Need at least 2 records.")
        model = None
        return

    print(f"Training model with {student_database.shape[0]} data points...")

    # Define the features (X) and the target (y)
    features = [
        'Previous_Semester_GPA', 'Midterm_Score_Average', 'Assignment_Score_Average',
        'High_School_Percentage', 'Study_Hours_Per_Day', 'Tenth_Grade_Percentage',
        'Attendance_Percentage', 'Number_of_Backlogs', 'Mental_Stress_Score',
        'Distance_From_Campus_KM'
    ]
    target = 'CGPA'

    X = student_database[features]
    y = student_database[target]

    # Initialize and train the Linear Regression model
    model = LinearRegression()
    model.fit(X, y)
    print("Model trained successfully!")

# --- NEW: API endpoint to add new data and trigger retraining ---
@app.route('/add_data', methods=['POST'])
def add_data():
    """
    Handles requests to add new student data to our database and retrain the model.
    The frontend must now send the actual CGPA for the new student.
    """
    global student_database
    try:
        # Get the JSON data sent from the frontend
        data = request.get_json()
        
        # Convert the new data into a DataFrame
        new_data_df = pd.DataFrame([data])
        
        # Append the new data to our global database
        student_database = pd.concat([student_database, new_data_df], ignore_index=True)
        
        print("\nNew data added:")
        print(new_data_df)
        
        # Retrain the model with the updated dataset
        train_model()
        
        return jsonify({'message': 'Data added and model retrained successfully', 'total_records': len(student_database)}), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 400


# --- API endpoint for making predictions (remains mostly the same) ---
@app.route('/predict', methods=['POST'])
def predict():
    """
    This function handles the prediction requests from the frontend.
    It now uses the most recently retrained model.
    """
    if model is None:
        return jsonify({'error': 'Model is not trained yet. Please add more data.'}), 500

    try:
        data = request.get_json()
        input_df = pd.DataFrame([data])
        
        features_order = [
            'Previous_Semester_GPA', 'Midterm_Score_Average', 'Assignment_Score_Average',
            'High_School_Percentage', 'Study_Hours_Per_Day', 'Tenth_Grade_Percentage',
            'Attendance_Percentage', 'Number_of_Backlogs', 'Mental_Stress_Score',
            'Distance_From_Campus_KM'
        ]
        input_df = input_df[features_order]

        prediction = model.predict(input_df)
        predicted_cgpa = prediction[0]
        predicted_cgpa = max(0, min(10, predicted_cgpa))

        return jsonify({'predicted_cgpa': round(predicted_cgpa, 2)})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # --- MODIFIED: Initialize the database with some starting data ---
    initial_csv_data = """Previous_Semester_GPA,Midterm_Score_Average,Assignment_Score_Average,High_School_Percentage,Study_Hours_Per_Day,Tenth_Grade_Percentage,Attendance_Percentage,Number_of_Backlogs,Mental_Stress_Score,Distance_From_Campus_KM,CGPA
8.5,88,92,91,6,92,95,0,3,5,8.8
7.2,75,80,85,4,88,80,1,5,12,7.5
9.1,94,96,95,7,96,98,0,2,2,9.3
6.5,68,72,78,3,80,75,2,7,25,6.7
"""
    student_database = pd.read_csv(io.StringIO(initial_csv_data))
    
    # Perform the initial training on startup
    train_model()
    
    # Run the Flask app
    app.run(debug=True, port=5000)

### Important Next Step
"""
To make this work, you will need to **update your frontend (index.html)** to do two things:

1.  Add a new input field in the form for the **actual CGPA**. This is crucial because the model needs the correct answer to learn from.
2.  Change the "Add Student Data" button's logic to send the complete form data (including the new CGPA field) to the new /add_data endpoint on your backend.

This new backend is ready to go. Once you update your frontend to send data to it, your application will become a dynamic learning syst
"""