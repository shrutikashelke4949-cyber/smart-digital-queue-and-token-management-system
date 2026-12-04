import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import date, time

# Load trained ML model
BASE_DIR = Path(__file__).parent
model = joblib.load(BASE_DIR / "appointment_model.pkl")

st.set_page_config(
    page_title="Smart Digital Queue",
    page_icon="🎫",
    layout="wide"
)

st.title("🎫 Smart Digital Queue Management System")
st.subheader("ML-Based Appointment Status Prediction")

st.write("Enter your appointment details below.")

with st.form("appointment_form"):

    doctor_id = st.text_input("Doctor ID", value="D004")

    reason = st.selectbox(
        "Reason for Visit",
        ["Consultation", "Follow-up", "Checkup"]
    )

    appointment_date = st.date_input(
        "Appointment Date",
        value=date.today()
    )

    appointment_time = st.time_input(
        "Appointment Time",
        value=time(10, 0)
    )

    submitted = st.form_submit_button("Predict Appointment Status")

if submitted:

    new_appointment = pd.DataFrame([{
        "doctor_id": doctor_id,
        "reason_for_visit": reason,
        "Year": appointment_date.year,
        "Month": appointment_date.month,
        "Day": appointment_date.day,
        "Hour": appointment_time.hour
    }])

    try:
        prediction = model.predict(new_appointment)

        st.success("Prediction Completed Successfully!")
        st.subheader("Appointment Prediction Result")
        st.write("Doctor ID:", doctor_id)
        st.write("Predicted Status:", prediction[0])

    except Exception as e:
        st.error(f"Prediction Error: {e}")