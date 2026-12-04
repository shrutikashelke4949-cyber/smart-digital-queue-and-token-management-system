import pandas as pd
import joblib

print("Loading ML Model...")

# Load trained model
model = joblib.load("appointment_model.pkl")

print("Model Loaded Successfully!")

# New patient details
new_appointment = pd.DataFrame([{
    "doctor_id": "D004",
    "reason_for_visit": "Consultation",
    "Year": 2023,
    "Month": 8,
    "Day": 15,
    "Hour": 10
}])

print("\nPredicting Appointment Status...")

# Prediction
prediction = model.predict(new_appointment)

print("\n========== RESULT ==========")
print("Doctor ID: D004")
print("Reason: Consultation")
print("Predicted Status:", prediction[0])
print("============================")