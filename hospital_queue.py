
# Smart Digital Queue and Token Management System

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("appointments.csv")

# Display Dataset
print("Hospital Appointment Dataset")
print(df.head())

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Total Appointments
print("\nTotal Appointments:", len(df))

# Total Patients
print("Total Patients:", df['patient_id'].nunique())

# Total Doctors
print("Total Doctors:", df['doctor_id'].nunique())

# Appointment Status
print("\nAppointment Status:")
print(df['status'].value_counts())

# Appointment Reasons
print("\nReason for Visit:")
print(df['reason_for_visit'].value_counts())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())


# GRAPH 1: Appointment Status
plt.figure(figsize=(7,5))
df['status'].value_counts().plot(
    kind='bar',
    title='Hospital Appointment Status'
)
plt.xlabel("Status")
plt.ylabel("Number of Appointments")
plt.tight_layout()
plt.show()


# GRAPH 2: Reason for Visit
plt.figure(figsize=(7,5))
df['reason_for_visit'].value_counts().plot(
    kind='bar',
    title='Patient Visit Reasons'
)
plt.xlabel("Reason")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.show()


# GRAPH 3: Appointment Status Pie Chart
plt.figure(figsize=(7,5))
df['status'].value_counts().plot(
    kind='pie',
    autopct='%1.1f%%',
    title='Appointment Status Distribution'
)
plt.ylabel("")
plt.show()


# GRAPH 4: Doctor Wise Appointments
plt.figure(figsize=(8,5))
df['doctor_id'].value_counts().sort_index().plot(
    kind='bar',
    title='Doctor Wise Appointments'
)
plt.xlabel("Doctor ID")
plt.ylabel("Total Appointments")
plt.tight_layout()
plt.show()


# GRAPH 5: Daily Appointment Count
df['appointment_date'] = pd.to_datetime(
    df['appointment_date']
)

daily = df.groupby('appointment_date').size()

plt.figure(figsize=(10,5))
daily.plot(
    title='Daily Hospital Appointments'
)
plt.xlabel("Date")
plt.ylabel("Number of Appointments")
plt.tight_layout()
plt.show()


# Final Result
print("\nAnalysis Completed Successfully!")
