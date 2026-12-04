import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
data = pd.read_csv(
    r"C:\Users\Shrutika\Desktop\smart digital queue\appoinment.csv"
)

print("Dataset Loaded Successfully!")
print("Total Records:", len(data))

# Extract date features
data["appointment_date"] = pd.to_datetime(
    data["appointment_date"]
)

data["Year"] = data["appointment_date"].dt.year
data["Month"] = data["appointment_date"].dt.month
data["Day"] = data["appointment_date"].dt.day

# Convert appointment time
data["Hour"] = pd.to_datetime(
    data["appointment_time"], format="mixed"
).dt.hour

# Remove unnecessary columns
data = data.drop(columns=[
    "appointment_id",
    "patient_id",
    "appointment_date",
    "appointment_time"
])

# Input and Output
X = data.drop("status", axis=1)
y = data["status"]

# Categorical columns
categorical = X.select_dtypes(
    include=["object"]
).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     categorical)
], remainder="passthrough")

# Random Forest Model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ))
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nML Model Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save Model
joblib.dump(model, "appointment_model.pkl")

print("\nModel Saved Successfully!")